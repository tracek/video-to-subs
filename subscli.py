#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import re
import subprocess
import click
import srt
from datetime import timedelta
from typing import List, Tuple, Optional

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

class NLLBTranslator(EN2PLTranslator):
    def __init__(self, model_id: str = "facebook/nllb-200-distilled-600M",
                 device: str = "auto", beam_size: int = 4, max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForSeq2SeqLM
        try:
            from transformers import NllbTokenizer as TokCls
        except Exception:
            from transformers import AutoTokenizer as TokCls

        # device string for .to()
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device_str = device
        self.device = torch.device(device)
        self.beam_size = beam_size
        self.max_new_tokens = max_new_tokens

        # Make src_lang explicit at construction time
        try:
            self.tok = TokCls.from_pretrained(model_id, use_fast=False, src_lang="eng_Latn")
        except TypeError:
            self.tok = TokCls.from_pretrained(model_id, use_fast=False)
            if hasattr(self.tok, "src_lang"):
                self.tok.src_lang = "eng_Latn"

        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.device)

        self.pol_bos = self.tok.convert_tokens_to_ids("pol_Latn")
        self.model.config.forced_bos_token_id = self.pol_bos

    def translate_lines(self, lines: List[str]) -> List[str]:
        safe_lines = [l if l.strip() else " " for l in lines]
        enc = self.tok(
            safe_lines,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

        gen = self.model.generate(
            **enc,
            num_beams=self.beam_size,
            max_new_tokens=self.max_new_tokens,
            no_repeat_ngram_size=3,
            forced_bos_token_id=self.pol_bos,
        )
        out = self.tok.batch_decode(gen, skip_special_tokens=True)
        return [("" if src.strip() == "" else tgt) for src, tgt in zip(lines, out)]

class OpusCT2Translator(EN2PLTranslator):
    def __init__(self, model_name: str = "Helsinki-NLP/opus-mt-en-pl", model_dir: Optional[str] = None, beam_size: int = 4):
        import ctranslate2
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if model_dir is None:
            model_dir = os.path.abspath("./ct2-opus-en-pl")
        if not os.path.isdir(model_dir) or not os.path.exists(os.path.join(model_dir, "model.bin")):
            from ctranslate2.converters import transformers as ct2_conv
            ct2_conv.convert_transformers_model(
                model_name_or_path=model_name,
                output_dir=model_dir,
                quantization="int8_float16",
            )
        self.translator = ctranslate2.Translator(model_dir)  # CPU on macOS
        self.beam_size = beam_size

    def translate_lines(self, lines: List[str]) -> List[str]:
        batches = [
            self.tokenizer.convert_ids_to_tokens(
                self.tokenizer.encode(line if line.strip() else " ", add_special_tokens=True)
            )
            for line in lines
        ]
        results = self.translator.translate_batch(
            batches,
            beam_size=self.beam_size,
            length_penalty=1.0,
            repetition_penalty=1.1,
            max_decoding_length=256,
        )
        outs = []
        for line, res in zip(lines, results):
            toks = res.hypotheses[0]
            ids = self.tokenizer.convert_tokens_to_ids(toks)
            txt = self.tokenizer.decode(ids, skip_special_tokens=True)
            outs.append("" if (line.strip() == "") else txt)
        return outs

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

def translate_subtitle_text(text: str, translator: EN2PLTranslator, mode: str) -> str:
    protected = _protect_tags(text)
    protected = _normalize_spaces(protected)
    units, index_map = split_text_for_mode(protected, mode=mode)
    translated_units = translator.translate_lines(units)
    out = reassemble_text(translated_units, index_map, mode=mode)
    out = _restore_tags(out)
    return out.strip()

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
    import torch
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    return device  # "mps" or "cpu"

def whisper_transcribe(wav_path: str, language_hint: str = "en",
                       whisper_model: str = "large-v3", device: str = "auto"):
    """
    Try MPS first; if we hit a SparseMPS (or any) failure, retry on CPU automatically.
    """
    import whisper
    dev = _safe_device(device)

    def _run(devstr: str):
        model = whisper.load_model(whisper_model, device=devstr)
        return model.transcribe(wav_path, language=language_hint, verbose=False)

    try:
        result = _run(dev)
    except Exception as e:
        # Known PyTorch MPS sparse op issue -> fallback to CPU seamlessly
        msg = str(e)
        if "SparseMPS" in msg or "aten::_sparse_coo_tensor_with_dims_and_tensors" in msg or dev == "mps":
            click.echo(f"   🔁 MPS failed ({e.__class__.__name__}: {e}). Falling back to CPU for STT…", err=True)
            result = _run("cpu")
        else:
            raise

    segs = result.get("segments") or []
    if not segs:
        raise RuntimeError(
            f"Whisper returned 0 segments for {os.path.basename(wav_path)} "
            f"(device attempted: {dev})."
        )
    return result

def whisperx_align(segments, wav_path: str, language_code: str, device: str = "auto"):
    import whisperx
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
@click.option("--whisper-model", default="large-v3", show_default=True, help="Whisper model id.")
@click.option("--stt-device", default="auto", show_default=True, help="STT device: auto|mps|cpu.")
@click.option("--align/--no-align", default=True, show_default=True, help="Use WhisperX forced alignment.")
@click.option("--backend", type=click.Choice(["nllb", "opus-ct2"]), default="nllb",
              help="Translation backend for EN→PL.")
@click.option("--nllb-model", default="facebook/nllb-200-distilled-600M", show_default=True,
              help="HF model id when backend=nllb.")
@click.option("--beam-size", default=4, show_default=True, help="Beam size for translation.")
@click.option("--mode", type=click.Choice(["lines", "block"]), default="lines", show_default=True,
              help="Translate per visual line or whole block.")
@click.option("--overwrite/--no-overwrite", default=True, show_default=True, help="Overwrite existing outputs.")
def main(input_dir, output_dir, audio_index, whisper_model, stt_device, align, backend, nllb_model, beam_size, mode, overwrite):
    """
    For every .mp4 in INPUT_DIR:
      1) extract WAV (mono, 16kHz)
      2) Whisper STT -> English SRT (tries MPS, falls back to CPU)
      3) (optional) WhisperX alignment for tighter timings
      4) Translate to Polish (timestamps unchanged)
      5) Write *.en.srt and *.pl.srt to OUTPUT_DIR
    """
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    click.echo(f"Output directory: {output_dir}")

    # Init translator once
    if backend == "nllb":
        translator = NLLBTranslator(model_id=nllb_model, device="auto", beam_size=beam_size)
    else:
        translator = OpusCT2Translator(beam_size=beam_size)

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
            stt = whisper_transcribe(wav, language_hint="en", whisper_model=whisper_model, device=stt_device)
            segments = stt.get("segments", [])
            lang = stt.get("language", "en")
            click.echo(f"   🗣️  Transcribed {len(segments)} segments (lang={lang})")
        except Exception as e:
            click.echo(f"   ❌ Whisper STT failed: {e}", err=True)
            continue

        # 3) Align (optional)
        if align and segments:
            aligned = whisperx_align(segments, wav_path=wav, language_code=lang, device=stt_device)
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
            for i, itm in enumerate(en_items, 1):
                txt = itm.content or ""
                pl_txt = translate_subtitle_text(txt, translator, mode=mode) if txt.strip() else txt
                out_items.append(srt.Subtitle(index=i, start=itm.start, end=itm.end, content=pl_txt))
            if overwrite or not os.path.exists(pl_srt_path):
                write_srt_file(out_items, pl_srt_path)
                click.echo(f"   🇵🇱 PL SRT -> {pl_srt_path}")
        except Exception as e:
            click.echo(f"   ❌ Translation failed: {e}", err=True)
            continue

    click.echo("\n✅ Done.")

if __name__ == "__main__":
    main()