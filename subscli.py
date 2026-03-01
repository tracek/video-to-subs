#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import re
import subprocess
from datetime import timedelta
from typing import List, Tuple, Optional

import click
import mlx_lm
import mlx_whisper
import srt
import torch
import whisperx
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from transformers import NllbTokenizer
except ImportError:
    NllbTokenizer = AutoTokenizer

# ---------------------------
# Tag helpers
# ---------------------------
_TAG_PATTERNS = [
    (re.compile(r"</?i>"), "__TAG_I__"),
    (re.compile(r"</?b>"), "__TAG_B__"),
    (re.compile(r"</?u>"), "__TAG_U__"),
    (re.compile(r"{\\i1}"), "__SRT_I_ON__"),
    (re.compile(r"{\\i0}"), "__SRT_I_OFF__"),
]

def _protect_tags(text: str) -> str:
    for pat, token in _TAG_PATTERNS:
        text = pat.sub(token, text)
    return text

def _restore_tags(text: str) -> str:
    for pat, token in _TAG_PATTERNS:
        text = text.replace(token, pat.pattern.strip("\\"))
    return text

def _normalize_spaces(t: str) -> str:
    return "\n".join(" ".join(line.split()) for line in t.splitlines())

# ---------------------------
# Translators
# ---------------------------

class EN2PLTranslator:
    def translate_lines(self, lines: List[str]) -> List[str]:
        raise NotImplementedError

    def translate_with_context(
        self,
        current: str,
        prev_english: List[str],
        prev_polish: List[str],
        mode: str,
    ) -> str:
        """Translate with optional context. Default ignores context."""
        # Defer to translate_subtitle_text (defined below)
        return _translate_subtitle_text_impl(current, self, mode)

class NLLBTranslator(EN2PLTranslator):
    # Phrases that signal NLLB EU-legal hallucination
    _HALLUCINATION_MARKERS = [
        "rozporządzenie", "komisja europejska", "wprowadzono w życie",
        "wprowadzono do obrotu", "dnia 1 stycznia", "dnia 1 lipca",
        "przepis", "ustawodaw", "decyzj", "(WE)", "(UE)",
    ]

    def __init__(self, model_id: str = "facebook/nllb-200-distilled-600M",
                 device: str = "auto", beam_size: int = 4, max_new_tokens: int = 256,
                 repetition_penalty: float = 1.5):
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device_str = device
        self.device = torch.device(device)
        self.beam_size = beam_size
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty

        try:
            self.tok = NllbTokenizer.from_pretrained(model_id, use_fast=False, src_lang="eng_Latn")
        except TypeError:
            self.tok = NllbTokenizer.from_pretrained(model_id, use_fast=False)
            if hasattr(self.tok, "src_lang"):
                self.tok.src_lang = "eng_Latn"

        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.device)
        self.pol_bos = self.tok.convert_tokens_to_ids("pol_Latn")

    def _is_hallucination(self, source: str, translation: str) -> bool:
        """Detect NLLB's EU-legal hallucination mode."""
        if not translation.strip():
            return False
        # Output absurdly longer than input is suspicious
        if len(translation) > len(source) * 3 + 50:
            return True
        lower = translation.lower()
        hits = sum(1 for m in self._HALLUCINATION_MARKERS if m in lower)
        return hits >= 2

    def _translate_single_safe(self, line: str) -> str:
        """Translate a single line with length-proportional cap and hallucination check."""
        if not line.strip():
            return ""
        enc = self.tok(
            [line],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        input_len = enc["input_ids"].shape[1]
        # Polish is ~1.2-1.5x longer than English; cap at 2x + small margin
        capped_max = min(self.max_new_tokens, int(input_len * 2) + 20)

        gen = self.model.generate(
            **enc,
            num_beams=self.beam_size,
            max_new_tokens=capped_max,
            no_repeat_ngram_size=3,
            repetition_penalty=self.repetition_penalty,
            forced_bos_token_id=self.pol_bos,
        )
        result = self.tok.batch_decode(gen, skip_special_tokens=True)[0]

        if self._is_hallucination(line, result):
            # Retry with greedy decoding and tighter cap
            gen = self.model.generate(
                **enc,
                num_beams=1,
                max_new_tokens=min(capped_max, input_len + 10),
                no_repeat_ngram_size=2,
                repetition_penalty=2.0,
                forced_bos_token_id=self.pol_bos,
            )
            result = self.tok.batch_decode(gen, skip_special_tokens=True)[0]

            if self._is_hallucination(line, result):
                click.echo(f"   [NLLB hallucination] Keeping original: {line[:80]}", err=True)
                return line
        return result

    def translate_lines(self, lines: List[str]) -> List[str]:
        return [self._translate_single_safe(line) for line in lines]

class GemmaMLXTranslator(EN2PLTranslator):
    """Gemma 3 via MLX for high-quality idiomatic EN→PL translation."""

    BASE_PROMPT = (
        "You are a professional subtitle translator. Translate the English text to Polish. "
        "Use natural, idiomatic Polish. Preserve formatting tags like <i>, </i>. "
        "Output ONLY the Polish translation, no explanations."
    )

    MAX_CONTEXT_TOKENS = 2000  # Conservative limit for context portion

    def __init__(self, model_id: str = "mlx-community/gemma-3-27b-it-4bit", max_tokens: int = 256, genre: Optional[str] = None):
        self.model, self.tokenizer = mlx_lm.load(model_id)
        self.max_tokens = max_tokens
        if genre:
            self.system_prompt = f"{self.BASE_PROMPT} The content is from a {genre}."
        else:
            self.system_prompt = self.BASE_PROMPT

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimate: ~4 chars per token for EN/PL."""
        return len(text) // 4

    def _trim_context(
        self, prev_english: List[str], prev_polish: List[str], max_tokens: int
    ) -> Tuple[List[str], List[str]]:
        """Remove oldest entries until context fits within budget."""
        prev_en = list(prev_english)
        prev_pl = list(prev_polish)
        while prev_en and self._estimate_tokens("\n".join(prev_en + prev_pl)) > max_tokens:
            prev_en = prev_en[1:]
            prev_pl = prev_pl[1:]
        return prev_en, prev_pl

    def _translate_single(self, text: str) -> str:
        if not text.strip():
            return text
        messages = [
            {"role": "user", "content": f"{self.system_prompt}\n\nEnglish: {text}"}
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        result = mlx_lm.generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=self.max_tokens,
        )
        # Clean up: take first line, strip whitespace and quotes
        result = result.strip().split('\n')[0].strip().strip('"').strip()
        return result

    def translate_lines(self, lines: List[str]) -> List[str]:
        return [self._translate_single(line) for line in lines]

    def translate_with_context(
        self,
        current: str,
        prev_english: List[str],
        prev_polish: List[str],
        mode: str,
    ) -> str:
        """Translate with dialogue context for better coherence."""
        if not current.strip():
            return current

        # Protect tags and normalize
        protected_current = _normalize_spaces(_protect_tags(current))

        # Trim context if exceeding token budget
        prev_en, prev_pl = self._trim_context(
            prev_english, prev_polish, self.MAX_CONTEXT_TOKENS
        )

        # Build context block
        context_lines = []
        for en, pl in zip(prev_en, prev_pl):
            context_lines.append(f"EN: {en}\nPL: {pl}")
        context_block = "\n\n".join(context_lines)

        # Build prompt with context
        if context_block:
            user_content = (
                f"{self.system_prompt}\n\n"
                f"Previous dialogue for context:\n{context_block}\n\n"
                f"Now translate:\nEnglish: {protected_current}"
            )
        else:
            user_content = f"{self.system_prompt}\n\nEnglish: {protected_current}"

        messages = [{"role": "user", "content": user_content}]
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

        result = mlx_lm.generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=self.max_tokens,
        )
        result = result.strip().split('\n')[0].strip().strip('"').strip()
        return _restore_tags(result)

# ---------------------------
# Text translation helpers
# ---------------------------

def split_text_for_mode(text: str, mode: str) -> Tuple[List[str], List[int]]:
    if mode == "lines":
        lines = text.splitlines() or [text]
        return lines, list(range(len(lines)))
    else:
        return [text], [0]

def reassemble_text(units: List[str], index_map: List[int], mode: str) -> str:
    if mode == "lines":
        return "\n".join(units)
    else:
        return units[0]

def _translate_subtitle_text_impl(text: str, translator: EN2PLTranslator, mode: str) -> str:
    """Core translation logic (no context)."""
    protected = _protect_tags(text)
    protected = _normalize_spaces(protected)
    units, index_map = split_text_for_mode(protected, mode=mode)
    translated_units = translator.translate_lines(units)
    out = reassemble_text(translated_units, index_map, mode=mode)
    out = _restore_tags(out)
    return out.strip()


def translate_subtitle_text(text: str, translator: EN2PLTranslator, mode: str) -> str:
    """Convenience wrapper for context-less translation."""
    return _translate_subtitle_text_impl(text, translator, mode)

# ---------------------------
# Audio/STT/Alignment
# ---------------------------

def run_ffmpeg_extract_wav(src_video: str, out_wav: str, audio_index: int = 0, overwrite: bool = True) -> None:
    if os.path.exists(out_wav) and not overwrite:
        return
    cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-i", src_video,
        "-map", f"0:a:{audio_index}",
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        out_wav,
    ]
    subprocess.run(cmd, check=True)

def _safe_device(device: str) -> str:
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return device

def whisper_transcribe(wav_path: str, language_hint: str = "en",
                       whisper_model: str = "mlx-community/whisper-large-v3-turbo"):
    """
    Transcribe using MLX Whisper (native Apple Silicon, no PyTorch MPS issues).
    """
    result = mlx_whisper.transcribe(
        wav_path,
        path_or_hf_repo=whisper_model,
        language=language_hint,
        verbose=False,
    )

    segs = result.get("segments") or []
    if not segs:
        raise RuntimeError(
            f"Whisper returned 0 segments for {os.path.basename(wav_path)}."
        )
    return result

def whisperx_align(segments, wav_path: str, language_code: str, device: str = "auto"):
    dev = _safe_device(device)
    try:
        align_model, metadata = whisperx.load_align_model(language_code=language_code, device=dev)
    except Exception as e:
        # If MPS has issues for aligner, go CPU
        click.echo(f"   🔁 Align model load failed on {dev} ({e}); retrying on CPU…", err=True)
        align_model, metadata = whisperx.load_align_model(language_code=language_code, device="cpu")
        dev = "cpu"
    audio = whisperx.load_audio(wav_path)
    try:
        aligned = whisperx.align(segments, align_model, metadata, audio, dev)
        return aligned.get("segments") or segments
    except Exception as e:
        click.echo(f"   ⚠️  Alignment failed ({e}); using raw Whisper timings", err=True)
        return segments

def segments_to_srt(segments) -> List[srt.Subtitle]:
    items = []
    for i, seg in enumerate(segments, 1):
        start = max(0.0, float(seg.get("start", 0.0)) or 0.0)
        end = max(start, float(seg.get("end", start + 0.1)) or (start + 0.1))
        text = (seg.get("text") or "").strip()
        items.append(srt.Subtitle(index=i, start=timedelta(seconds=start), end=timedelta(seconds=end), content=text))
    return items

def write_srt_file(subs: List[srt.Subtitle], out_path: str):
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(srt.compose(subs))

# ---------------------------
# CLI
# ---------------------------

@click.command(context_settings=dict(help_option_names=["-h", "--help"]))
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("output_dir", type=click.Path())
@click.option("--audio-index", default=0, show_default=True, help="Which audio track to extract (0-based).")
@click.option("--whisper-model", default="mlx-community/whisper-large-v3-turbo", show_default=True,
              help="MLX Whisper model (e.g. mlx-community/whisper-large-v3-turbo, mlx-community/whisper-large-v3).")
@click.option("--align-device", default="auto", show_default=True, help="WhisperX alignment device: auto|mps|cpu.")
@click.option("--align/--no-align", default=True, show_default=True, help="Use WhisperX forced alignment.")
@click.option("--backend", type=click.Choice(["nllb", "gemma-mlx"]), default="nllb",
              help="Translation backend for EN→PL.")
@click.option("--nllb-model", default="facebook/nllb-200-distilled-600M", show_default=True,
              help="HF model id when backend=nllb.")
@click.option("--gemma-model", default="mlx-community/gemma-3-27b-it-4bit", show_default=True,
              help="MLX model id when backend=gemma-mlx.")
@click.option("--beam-size", default=4, show_default=True, help="Beam size for translation.")
@click.option("--repetition-penalty", default=1.5, show_default=True, type=float,
              help="Repetition penalty for NLLB (higher = less repetition, 1.0 = off).")
@click.option("--mode", type=click.Choice(["lines", "block"]), default="lines", show_default=True,
              help="Translate per visual line or whole block.")
@click.option("--context-window", default=3, show_default=True, type=int,
              help="Previous subtitles as context for gemma-mlx (0=disable).")
@click.option("--genre", default=None, type=str,
              help="Content genre hint for translation (e.g. 'science entertainment TV series').")
@click.option("--overwrite/--no-overwrite", default=True, show_default=True, help="Overwrite existing outputs.")
def main(input_dir, output_dir, audio_index, whisper_model, align_device, align, backend, nllb_model, gemma_model, beam_size, repetition_penalty, mode, context_window, genre, overwrite):
    """
    For every .mp4 in INPUT_DIR:
      1) extract WAV (mono, 16kHz)
      2) MLX Whisper STT -> English SRT (native Apple Silicon)
      3) (optional) WhisperX alignment for tighter timings
      4) Translate to Polish (timestamps unchanged)
      5) Write *.en.srt and *.pl.srt to OUTPUT_DIR
    """
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    click.echo(f"Output directory: {output_dir}")

    # Init translator once
    if backend == "nllb":
        translator = NLLBTranslator(model_id=nllb_model, device="auto", beam_size=beam_size,
                                     repetition_penalty=repetition_penalty)
    elif backend == "gemma-mlx":
        translator = GemmaMLXTranslator(model_id=gemma_model, genre=genre)
    else:
        raise click.ClickException(f"Unknown backend: {backend}")

    # Find videos
    mp4s = [os.path.join(root, f)
            for root, _, files in os.walk(input_dir)
            for f in files if f.lower().endswith(".mp4")]
    if not mp4s:
        click.echo("No .mp4 files found.", err=True)
        sys.exit(2)

    for vid in mp4s:
        base = os.path.splitext(os.path.basename(vid))[0]
        wav = os.path.join(output_dir, f"{base}.wav")
        en_srt_path = os.path.join(output_dir, f"{base}.en.srt")
        pl_srt_path = os.path.join(output_dir, f"{base}.pl.srt")

        click.echo(f"\n🎬 Processing: {vid}")

        # 1) Extract audio
        try:
            run_ffmpeg_extract_wav(vid, wav, audio_index=audio_index, overwrite=overwrite)
            click.echo(f"   🎧 Audio -> {wav}")
        except subprocess.CalledProcessError as e:
            click.echo(f"   ❌ ffmpeg failed on {vid}: {e}", err=True)
            continue

        # 2) STT
        try:
            stt = whisper_transcribe(wav, language_hint="en", whisper_model=whisper_model)
            segments = stt.get("segments", [])
            lang = stt.get("language", "en")
            click.echo(f"   Transcribed {len(segments)} segments (lang={lang})")
        except Exception as e:
            click.echo(f"   STT failed: {e}", err=True)
            continue

        # 3) Align (optional)
        if align and segments:
            aligned = whisperx_align(segments, wav_path=wav, language_code=lang, device=align_device)
            if aligned and len(aligned) >= 1:
                segments = aligned
                click.echo(f"   ⏱️  Aligned segments: {len(segments)}")
            else:
                click.echo("   ⚠️  Alignment produced 0 items; keeping raw timings")

        # 4) Write EN SRT
        en_items = segments_to_srt(segments)
        click.echo(f"   🧾 Building EN SRT with {len(en_items)} items")
        try:
            if overwrite or not os.path.exists(en_srt_path):
                write_srt_file(en_items, en_srt_path)
                click.echo(f"   📝 EN SRT -> {en_srt_path}")
        except Exception as e:
            click.echo(f"   ❌ Writing EN SRT failed: {e}", err=True)
            continue

        # 5) Translate to PL (timestamps unchanged)
        try:
            out_items = []
            translated_cache: List[str] = []  # Store translations for context

            with click.progressbar(en_items, label="   Translating", show_pos=True) as bar:
                for i, itm in enumerate(bar):
                    txt = itm.content or ""
                    if not txt.strip():
                        pl_txt = txt
                    elif context_window > 0:
                        # Build context from previous N subtitles
                        ctx_start = max(0, i - context_window)
                        prev_en = [en_items[j].content or "" for j in range(ctx_start, i)]
                        prev_pl = translated_cache[ctx_start:i]
                        pl_txt = translator.translate_with_context(
                            current=txt,
                            prev_english=prev_en,
                            prev_polish=prev_pl,
                            mode=mode,
                        )
                    else:
                        pl_txt = translate_subtitle_text(txt, translator, mode=mode)

                    out_items.append(srt.Subtitle(index=i + 1, start=itm.start, end=itm.end, content=pl_txt))
                    translated_cache.append(pl_txt)

            if overwrite or not os.path.exists(pl_srt_path):
                write_srt_file(out_items, pl_srt_path)
                click.echo(f"   🇵🇱 PL SRT -> {pl_srt_path}")
        except Exception as e:
            click.echo(f"   ❌ Translation failed: {e}", err=True)
            continue

    click.echo("\n✅ Done.")

if __name__ == "__main__":
    main()