"""Download the Sen1Floods11 JRCWaterHand layer (446 small GeoTIFFs) from the public GCS bucket."""
import os, sys, urllib.request
HL = os.path.join(os.environ.get("SEN1FLOODS11_BASE", "data"), "sen1floods11/v1.1/data/flood_events/HandLabeled")
URL = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/JRCWaterHand/"
out = os.path.join(HL, "JRCWaterHand"); os.makedirs(out, exist_ok=True)
chips = sorted(f.replace("_S1Hand.tif", "") for f in os.listdir(os.path.join(HL, "S1Hand")) if f.endswith("_S1Hand.tif"))
ok = fail = 0
for c in chips:
    f = f"{c}_JRCWaterHand.tif"; dst = os.path.join(out, f)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        ok += 1; continue
    try:
        urllib.request.urlretrieve(URL + f, dst); ok += 1
    except Exception as e:
        fail += 1; print("FAIL", f, e)
        if fail >= 3 and ok == 0:
            sys.exit("No internet access to storage.googleapis.com from this node -> download on your PC and scp.")
print(f"{ok}/{len(chips)} files in {out}, {fail} failures")
