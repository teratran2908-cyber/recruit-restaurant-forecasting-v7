"""Chạy pipeline của notebook rồi chép kết quả app cần vào thư mục outputs_real/ hoặc outputs_demo/.

Dữ liệu thật:   python pipeline/run.py --data <thư mục Recruit> --weather <quan_thoi_tiet.csv>
Dữ liệu demo:   python pipeline/run.py --demo --fast
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ["app_data.csv", "app_scenarios.csv", "app_stores.csv", "manifest.json", "07_validation.csv",
        "08_test.csv", "11_policies.csv", "19_summary.csv", "20_morning_staff.csv"]

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path)
p.add_argument("--weather", type=Path)
p.add_argument("--demo", action="store_true", help="sinh và dùng dữ liệu mô phỏng")
p.add_argument("--fast", action="store_true", help="chạy nhanh để thử, số kém chính xác hơn")
p.add_argument("--out", type=Path, help="nơi chép kết quả cho app")
p.add_argument("--work", type=Path, help="thư mục làm việc")
args = p.parse_args()

if args.demo:
    args.data = ROOT / "data_sim"
    args.weather = args.data / "quan_thoi_tiet.csv"
    subprocess.run([sys.executable, str(ROOT / "pipeline" / "simulate_data.py"), "--out", str(args.data)], check=True)
if not args.data or not args.data.is_dir():
    sys.exit("Cần --data <thư mục chứa các file CSV> (hoặc --demo)")
weather = args.weather or args.data / "quan_thoi_tiet.csv"
if not weather.exists():
    print(f"CẢNH BÁO: không thấy {weather}; pipeline sẽ tự chọn quán và bỏ feature thời tiết")

work = (args.work or ROOT / "work").resolve()
work.mkdir(parents=True, exist_ok=True)
env = {**os.environ, "DATA_DIR": str(args.data.resolve()), "WEATHER_CSV": str(weather.resolve()),
       "FAST": "1" if args.fast else "0", "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
subprocess.run([sys.executable, str(ROOT / "pipeline" / "recruit_pipeline.py")], cwd=work, env=env, check=True)

dest = args.out or ROOT / ("outputs_demo" if args.demo else "outputs_real")
dest.mkdir(parents=True, exist_ok=True)
for name in KEEP:
    shutil.copy(work / "outputs_v3" / name, dest / name)
print(f"Xong. App sẽ đọc từ {dest}. Toàn bộ bảng và hình nằm ở {work / 'outputs_v3'}")
