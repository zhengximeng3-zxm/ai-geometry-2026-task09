"""Record real viewer states and measured evaluation outputs into a captioned MP4."""

import argparse
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

from encoder import Encoder
from evaluate import fixtures
from recognize import identify
from viewer import write_view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--browser", default="msedge")
    p.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc")
    args = p.parse_args()
    out = Path("results").resolve()
    model = Encoder("local")
    table = json.loads((out / "benchmark.json").read_text())
    total = sum(x["expected_instances"] for x in table if x["method"] == "hybrid")
    score = {
        m: sum(x["correct_instances"] for x in table if x["method"] == m)
        for m in ["rules", "adaptive-rules", "hybrid"]
    }
    with TemporaryDirectory() as temp, sync_playwright() as pw:
        temp = Path(temp)
        browser = pw.chromium.launch(channel=args.browser, headless=True)
        page = browser.new_page(
            viewport={"width": 1280, "height": 720}, device_scale_factor=1
        )
        pages = {
            "original": out / "room.html",
            "crowded": out / "crowded" / "room.html",
        }
        for name, raw, _, _ in fixtures(args.input):
            if name in ["pedestal-chair", "shelf", "rigid-shuffle", "independent-wide"]:
                folder = temp / name
                folder.mkdir()
                write_view(raw, identify(raw, model), folder)
                pages[name] = folder / "room.html"
        font = ImageFont.truetype(args.font, 24)
        steps = [
            (
                "original",
                "chair",
                False,
                None,
                "从官方模型包读取坐标和三角面。移除材质、名称、类别和原始对象分组。",
            ),
            (
                "original",
                "chair",
                True,
                None,
                "几何区域按面积采样 10,000 点。OpenShape 给出类别排序，右侧显示实际余弦分数。",
            ),
            (
                "original",
                "chair",
                True,
                "support 1",
                "原始椅子由一个网格构成。按座面高度与连通区域标出座面、椅背和四个支撑。",
            ),
            (
                "original",
                "door",
                True,
                "door hardware",
                "门扇、把手、两根侧框与横梁归入同一扇门，宿主墙编号见右侧。",
            ),
            (
                "original",
                "window",
                False,
                None,
                "窗框的形状得分首选画框。只检测宿主墙时，框内 25 条射线全部穿过。",
            ),
            (
                "original",
                "picture frame",
                False,
                None,
                "画框后方 25 条射线均命中墙体。结合宿主墙证据区分两个外观相近的框。",
            ),
            (
                "rigid-shuffle",
                "window",
                False,
                None,
                "改变原点、转动房间并打乱全部三角面，重新识别并关联到当前场景的墙。",
            ),
            (
                "pedestal-chair",
                "chair",
                True,
                None,
                "程序生成的单柱椅：四脚几何规则漏检，OpenShape 将整件候选识别为椅子。",
            ),
            (
                "shelf",
                "unknown",
                True,
                None,
                "置物架的横板容易触发座面规则。形状识别不支持椅子，系统输出未知。",
            ),
            (
                "independent-wide",
                "door",
                False,
                None,
                "独立生成房间：门改到另一侧，窗偏离中心，修改开门角度，再从匿名三角面识别。",
            ),
            (
                "original",
                "chair",
                False,
                None,
                f"{len(table) // 3} 个场景。正确实例：尺寸规则 {score['rules']}/{total}，支撑规则 {score['adaptive-rules']}/{total}，混合方法 {score['hybrid']}/{total}。",
            ),
            (
                "original",
                "chair",
                False,
                None,
                "测试范围为单层、水平地板的矩形房间。新房型和真实扫描仍需独立评测。",
            ),
        ]
        steps.insert(
            3,
            (
                "crowded",
                "chair",
                False,
                None,
                "两把椅子仅隔 2 厘米。左右两组和合并一组分别送入 OpenShape；右栏显示最弱组的分差。",
            ),
        )
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1280x800",
                "-r",
                "4",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "24",
                "-movflags",
                "+faststart",
                str(out / "demo.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        failures = []
        page.on("pageerror", lambda exc: failures.append(str(exc)))
        try:
            for n, (scene, kind, alone, part, caption) in enumerate(steps):
                page.goto(pages[scene].as_uri())
                page.evaluate("k=>choose(data.findIndex(d=>d.object.class===k))", kind)
                page.locator("#isolate").set_checked(alone)
                if part:
                    page.evaluate(
                        """k=>{const o=data[selected].object;const all=[null,...o.regions.map(r=>r.role),...Object.keys(o.part_regions||{})];const j=all.indexOf(k);if(j<0)throw Error(k);part.value=j;part.onchange()}""",
                        part,
                    )
                for frame in range(20):
                    page.evaluate(
                        "angle=>{yaw=angle;pitch=.32;draw()}",
                        (-0.44 if kind != "picture frame" else 0.80) + frame * 0.018,
                    )
                    picture = Image.open(io.BytesIO(page.screenshot())).convert("RGB")
                    image = Image.new("RGB", (1280, 800), "#163f43")
                    image.paste(picture)
                    draw = ImageDraw.Draw(image)
                    text = caption
                    lines = []
                    while draw.textlength(text, font=font) > 1180:
                        split = (
                            next(
                                i
                                for i in range(1, len(text) + 1)
                                if draw.textlength(text[:i], font=font) > 1180
                            )
                            - 1
                        )
                        lines.append(text[:split])
                        text = text[split:]
                    lines.append(text)
                    draw.multiline_text(
                        (35, 727), "\n".join(lines), font=font, fill="white", spacing=2
                    )
                    proc.stdin.write(image.tobytes())
                    if n == 0 and frame == 8:
                        picture.save(out / "preview.png")
        finally:
            proc.stdin.close()
            code = proc.wait()
            browser.close()
        if code or failures:
            raise RuntimeError((code, failures))


if __name__ == "__main__":
    main()
