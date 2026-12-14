"""Gom dataset nhiều nguồn, lọc ảnh mờ/nhiễu, ghi lại nguồn + giấy phép."""
import argparse, csv, io, os, random, time, zipfile
import numpy as np, requests
from PIL import Image
from common import CFG, ROOT, WORK, images

UA = {"User-Agent": "sr-student-trainer/1.1 (+https://github.com/%s)" % os.getenv("GITHUB_REPOSITORY", "local/sr")}
MIN_TRAIN = 20
_blocked = set()          # máy chủ đã từ chối liên tục thì thôi, không gọi tiếp
DIV2K = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_{}_HR.zip"

def clean_enough(im):
    if min(im.size) < 768: return False
    g = np.array(im.convert("L"), np.float32)
    h, w = (g.shape[0] // 32) * 32, (g.shape[1] // 32) * 32
    g = g[:h, :w]
    lap = np.abs(4*g[1:-1,1:-1] - g[:-2,1:-1] - g[2:,1:-1] - g[1:-1,:-2] - g[1:-1,2:])
    lh, lw = (lap.shape[0] // 32) * 32, (lap.shape[1] // 32) * 32
    tiles = lap[:lh, :lw].reshape(lh//32, 32, lw//32, 32).mean((1, 3))
    # quá mờ: không có chi tiết; vùng phẳng nhất vẫn gợn: ảnh gốc bị nhiễu -> dạy model rỗ
    return np.percentile(tiles, 90) > 6 and np.percentile(tiles, 10) < 6

def fetch(url):
    """Tải chậm rãi; gặp 429 thì chờ theo Retry-After, vẫn bị chặn thì bỏ cả máy chủ đó."""
    host = url.split("/")[2]
    if host in _blocked: raise RuntimeError(host + " đang giới hạn, bỏ qua")
    for attempt in range(3):
        time.sleep(1.5)
        r = requests.get(url, headers=UA, timeout=60)
        if r.status_code != 429:
            r.raise_for_status(); return r
        wait = r.headers.get("Retry-After", "")
        time.sleep(min(int(wait) if wait.isdigit() else 10 * (attempt + 1), 60))
    _blocked.add(host)
    raise RuntimeError(host + " trả 429 nhiều lần")

def save(url, name, lic, page, out, log):
    if (out / name).exists(): return
    r = fetch(url)
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    if clean_enough(im):
        im.thumbnail((2048, 2048), Image.LANCZOS)
        im.save(out / name); log.writerow([name, lic, page])

def commons(n, out, log):
    cats = ["Featured pictures of people", "Featured pictures of architecture", "Featured pictures of animals",
            "Featured pictures of plants", "Featured pictures of landscapes", "Featured pictures of food"]
    for c in cats:
        r = requests.get("https://commons.wikimedia.org/w/api.php", headers=UA, timeout=60, params={
            "action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": "Category:" + c,
            "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 1920}).json()
        pages = list(r.get("query", {}).get("pages", {}).values()); random.shuffle(pages)
        for p in pages[: n // len(cats) + 1]:
            try:
                i = p["imageinfo"][0]; lic = i["extmetadata"].get("LicenseShortName", {}).get("value", "?")
                if not lic.lower().startswith(("cc0", "public domain", "cc by")): continue
                save(i["thumburl"], f"commons_{p['pageid']}.png", lic, i["descriptionurl"], out, log)
            except Exception as e: print("bỏ qua:", e)

def openverse(n, out, log):
    for q in ["portrait", "texture", "city street", "illustration", "text sign", "night"]:
        r = requests.get("https://api.openverse.org/v1/images/", headers=UA, timeout=60,
                         params={"q": q, "license": "cc0,pdm", "size": "large", "page_size": 20, "excluded_source": "wikimedia"}).json()
        for i in r.get("results", [])[: n // 6 + 1]:
            try: save(i["url"], f"openverse_{i['id']}.png", i["license"], i["foreign_landing_url"], out, log)
            except Exception as e: print("bỏ qua:", e)

def div2k(split, out):
    z = WORK / f"div2k_{split}.zip"
    with requests.get(DIV2K.format(split), stream=True, timeout=120, headers=UA) as r:
        r.raise_for_status()
        with open(z, "wb") as f:
            for c in r.iter_content(1 << 20): f.write(c)
    with zipfile.ZipFile(z) as a:
        for m in a.namelist():
            if m.endswith(".png"): (out / m.split("/")[-1]).write_bytes(a.read(m))
    z.unlink()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", type=int, default=150); ap.add_argument("--div2k-train", action="store_true")
    a = ap.parse_args()
    train, val = WORK / "data/train", WORK / "data/val"
    train.mkdir(parents=True, exist_ok=True); val.mkdir(parents=True, exist_ok=True)
    if not images(val):
        div2k("valid", val)                       # chỉ dùng để chấm điểm, không bao giờ train
    if a.div2k_train and not list(train.glob("0*.png")):
        try: div2k("train", train)
        except Exception as e: print("DIV2K train lỗi:", e)
    with open(WORK / "data/SOURCES.csv", "a", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        for src in (commons, openverse):
            try: src(a.web // 2, train, log)
            except Exception as e: print(src.__name__, "lỗi:", e)
    for p in images(ROOT / "data/custom"):        # ảnh riêng của bạn
        Image.open(p).convert("RGB").save(train / f"custom_{p.stem}.png")
    if len(images(train)) < MIN_TRAIN:            # nguồn web lỗi: dùng DIV2K làm nền
        print(f"Chỉ có {len(images(train))} ảnh, tải thêm DIV2K train (~3.5 GB)")
        div2k("train", train)
    print("train:", len(images(train)), "| val:", len(images(val)))
    if len(images(train)) < MIN_TRAIN: raise SystemExit("Quá ít ảnh train (<20).")
