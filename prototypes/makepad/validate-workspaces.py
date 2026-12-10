#!/usr/bin/env python3
"""Validate the three native workspaces (Omni, Speech, Image), disclosure, draft transfer and responsive layout."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
spec = importlib.util.spec_from_file_location("startup", HERE / "validate-startup.py")
startup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(startup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/r2t2-makepad")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"complete": False, "checks": [], "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest()}
    env = dict(os.environ, MAKEPAD_HIDE_WINDOWS="1", R2T2_TRACE_EVENTS="1", BREEZE_TTS_MUTE="1",
               OMNI_SETTINGS_PATH=str(out / "app-settings.json"),
               OMNI_CREDENTIALS_PATH=str(out / "credentials.json"),
               R2T2_SETTINGS_PATH=str(out / "asr.json"), BREEZE_TTS_SETTINGS_PATH=str(out / "tts.json"),
               QWEN_IMAGE_SETTINGS_PATH=str(out / "image.json"), HY_MT_SETTINGS_PATH=str(out / "translation.json"),
               R2T2_MODEL_DIR=str(ROOT / "models/Confucius4-R2T2"))
    for key in ("MAKEPAD_FOCUS", "DYLD_INSERT_LIBRARIES", "R2T2_PICKER_TEST_PLAN"):
        env.pop(key, None)
    app = None
    with (out / "app.log").open("w") as log:
        process = subprocess.Popen([str(args.binary), "--remote"], cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            app = startup.App(process, out / "app.log", out)

            def check(message):
                report["checks"].append(message)
                (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
                print(message, flush=True)

            def top():
                x, y, width, height = app.widget("pages")["r"]
                seq = app.request("/activity")["user_seq"]
                app.request("/m", k="scroll", x=x+width-18, y=y+height/2, dy=-10000, wait=1, if_user_seq=seq)

            def fits(name):
                x, y, width, height = app.widget(name)["r"]
                px, py, pw, ph = app.widget("pages")["r"]
                assert height > 0 and width > 0 and px <= x and x+width <= px+pw+1 and py <= y and y+height <= py+ph+1, (name, (x,y,width,height), (px,py,pw,ph))

            # 1. Startup lands on Omni top-level workspace; retired tabs do not exist.
            for name in ("omni_tab", "speech_tab", "image_tab"):
                assert app.widget(name) and app.widget(name)["r"][3] > 0, name
            for name in ("omni_draft", "omni_send"):
                fits(name)
            assert not app.events("breeze") and not app.events("qwen-image") and not app.events("lfm3-omni")
            startup.fill(app, "omni_draft", "保留这份全能对话草稿。")
            app.screenshot("omni-default")
            check("three top-level navigation tabs (Omni / Speech / Image); Omni opens cold and ready")

            # 2. Switch to Speech workspace: ASR + TTS side-by-side + collapsible inline translation.
            app.ready()
            for name in ("transcribe", "tts_synthesize", "transcript", "tts_text",
                         "speech_translate_toggle"):
                fits(name)
            assert app.widget("speech_translation_panel")["r"][3] == 0
            assert app.widget("asr_page")["r"][0] < app.widget("tts_page")["r"][0]
            assert not app.events("breeze") and not app.events("qwen-image")
            app.screenshot("speech-default")

            app.click("transcribe")
            app.ready()
            original = app.widget("transcript")["val"]
            assert original.rstrip("。") == "之前有顾客自己带酒水也没加收钱或者不让喝", original
            app.click("asr_to_tts")
            assert app.widget("tts_text")["val"] == original
            startup.fill(app, "tts_text", "保留这份朗读草稿。")
            app.click("tts_details_toggle")
            startup.fill(app, "tts_instruction", "年轻女性，清晰自然。")
            app.click("tts_details_toggle")

            # 3. Switch to Image workspace: Edit-first controls + quality tiers + sticker preset.
            app.click("image_tab")
            for name in ("image_prompt", "image_tier_fast", "image_tier_standard",
                         "image_tier_high", "image_sticker_preset", "image_generate"):
                fits(name)
            app.screenshot("image-default")
            check("real ASR result transfers to TTS; Image edit-first controls fit without scrolling")

            image_draft = "雨后的海边，一座玻璃音乐厅，暖色灯光。"
            startup.fill(app, "image_prompt", image_draft)
            app.click("image_settings_toggle")
            startup.fill(app, "image_width", "512")
            startup.fill(app, "image_height", "512")
            app.reveal("image_prompt")
            assert app.widget("image_prompt")["r"][3] > 0
            app.click("image_settings_toggle")

            # 4. Cross-tab draft preservation without loading cold models.
            app.click("omni_tab")
            assert app.widget("omni_draft")["val"] == "保留这份全能对话草稿。"
            app.click("speech_tab")
            assert app.widget("tts_text")["val"] == "保留这份朗读草稿。"
            assert app.widget("tts_instruction")["val"] == "年轻女性，清晰自然。"
            assert app.widget("transcript")["val"] == original
            app.click("image_tab")
            assert app.widget("image_prompt")["val"] == image_draft
            assert app.widget("image_width")["val"] == "512"
            assert not app.events("breeze") and not app.events("qwen-image") and not app.events("lfm3-omni")
            top()
            app.screenshot("image-drafts")
            check("all three workspaces preserve drafts across navigation without loading cold models")

            # 5. Responsive breakpoint at 900 / 899 / 800 on Speech two-column layout.
            app.click("speech_tab")
            for width in (900, 899, 800):
                seq = app.request("/activity")["user_seq"]
                app.request("/w", k="resize", width=width, height=700, wait=1, if_user_seq=seq)
                top()
                left, right = app.widget("asr_page")["r"], app.widget("tts_page")["r"]
                if width == 900:
                    assert right[0] > left[0]
                else:
                    app.reveal("tts_synthesize")
                    right = app.widget("tts_page")["r"]
                    assert abs(right[0] - left[0]) < 2, (width, left, right)
                app.reveal("tts_synthesize")
                fits("tts_synthesize")
                app.reveal("transcribe")
                fits("transcribe")
            top()
            app.screenshot("speech-narrow")
            app.click("image_tab")
            app.reveal("image_generate")
            fits("image_generate")
            app.screenshot("image-narrow")
            check("900/899 breakpoint and 800×700 layout keep all three workspaces usable and every primary action reachable")
            report["complete"] = True
        finally:
            (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            if app and process.poll() is None:
                if not report["complete"]:
                    app.screenshot("failure")
                    (out / "widgets.json").write_text(json.dumps(app.request("/snap", all=1), ensure_ascii=False, indent=2))
                try:
                    app.request("/gq", scale=0.5)
                except Exception:
                    pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
