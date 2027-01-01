"""Trợ lý nhập hàng và xếp ca: giao diện cho kết quả của pipeline (tua lại dữ liệu quá khứ)."""
import importlib.util
import io
import json
import math
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import deque
import unicodedata
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
NEEDED = ["app_data.csv", "app_scenarios.csv", "app_stores.csv", "manifest.json"]
OPTIONAL = ["07_validation.csv", "08_test.csv", "11_policies.csv", "19_summary.csv", "20_morning_staff.csv"]
WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"]

st.set_page_config(page_title="Trợ lý nhập hàng và xếp ca", layout="wide")


# ---------- dữ liệu ----------
def read_files(files: dict):
    """files: tên file -> bytes."""
    data = pd.read_csv(io.BytesIO(files["app_data.csv"]), parse_dates=["date"])
    scen = pd.read_csv(io.BytesIO(files["app_scenarios.csv"]), parse_dates=["date"])
    stores = pd.read_csv(io.BytesIO(files["app_stores.csv"]))
    manifest = json.loads(files["manifest.json"])
    data = data.merge(scen, on=["air_store_id", "date"], validate="one_to_one")
    tables = {n: pd.read_csv(io.BytesIO(files[n]), index_col=0) for n in OPTIONAL if n in files}
    return data, stores, manifest, tables


@st.cache_data
def load_folder(folder: str):
    return read_files({n: (Path(folder) / n).read_bytes() for n in NEEDED + OPTIONAL if (Path(folder) / n).exists()})


RAW = ["air_visit_data", "air_reserve", "hpg_reserve", "store_id_relation", "air_store_info", "date_info"]
PIPELINE_LIBS = ["lightgbm", "xgboost", "catboost", "torch", "statsmodels", "sklearn", "scipy", "matplotlib",
                 "seaborn", "IPython"]


def raw_name(filename):
    """'air_reserve.csv.zip' -> 'air_reserve'; tên lạ thì trả về None."""
    stem = re.sub(r"(\.csv)?(\.zip|\.gz)?$", "", filename)
    return stem if stem in RAW + ["hpg_store_info", "quan_thoi_tiet"] and stem != filename else None


def run_pipeline(raw_files, fast):
    """Chạy pipeline trên file gốc vừa tải lên, trả về các file kết quả (chỉ giữ trong phiên này)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "data").mkdir()
        for name, content in raw_files.items():
            (tmp / "data" / name).write_bytes(content)
        command = [sys.executable, "-u", str(ROOT / "pipeline" / "run.py"), "--data", str(tmp / "data"),
                   "--out", str(tmp / "out"), "--work", str(tmp / "work")] + (["--fast"] if fast else [])
        tail = deque(maxlen=12)
        with st.status("Đang chạy pipeline, đừng đóng hoặc tải lại trang...", expanded=True) as status:
            box = st.empty()
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace")
            try:
                for line in process.stdout:
                    tail.append(line.rstrip()[:160])
                    box.code("\n".join(tail))
                code = process.wait()
            finally:
                if process.poll() is None:  # người dùng dừng hoặc chạy lại trang
                    process.kill()
            status.update(label="Đã chạy xong" if code == 0 else f"Pipeline bị lỗi (mã {code})",
                          state="complete" if code == 0 else "error", expanded=code != 0)
        if code != 0:
            return None
        return {n: (tmp / "out" / n).read_bytes() for n in NEEDED + OPTIONAL if (tmp / "out" / n).exists()}


with st.sidebar:
    st.header("Dữ liệu")
    uploads = st.file_uploader("Tải lên file dữ liệu gốc hoặc file kết quả", type=["zip", "gz", "csv", "json"],
                               accept_multiple_files=True,
                               help="Gốc: " + ", ".join(RAW) + " (.csv hoặc .csv.zip). Kết quả: " + ", ".join(NEEDED))

uploaded = {f.name: f.getvalue() for f in uploads or []}
raw_files = {n: b for n, b in uploaded.items() if raw_name(n)}
if raw_files:
    lacking = [t for t in RAW if t not in {raw_name(n) for n in raw_files}]
    absent = [m for m in PIPELINE_LIBS if importlib.util.find_spec(m) is None]
    with st.sidebar:
        if lacking:
            st.warning("Còn thiếu file gốc: " + ", ".join(lacking))
        elif absent:
            st.error("Máy chạy app chưa cài: " + ", ".join(absent) + ". Chạy `pip install -r requirements-pipeline.txt`.")
        else:
            fast = st.checkbox("Chạy nhanh (số kém chính xác hơn)", value=True)
            st.caption("Có thể mất từ vài chục phút trở lên, tùy máy.")
            if st.button("Chạy pipeline", type="primary"):
                st.session_state.pop("result", None)
                result = run_pipeline(raw_files, fast)
                if result:
                    st.session_state["result"] = result

result = st.session_state.get("result")
if result:
    with st.sidebar:
        st.success("Đang hiển thị kết quả vừa chạy từ file bạn tải lên.")
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for name, content in result.items():
                z.writestr(name, content)
        st.download_button("Tải kết quả về (để khỏi chạy lại)", archive.getvalue(), "ket_qua.zip")
        if st.button("Bỏ kết quả này"):
            del st.session_state["result"]
            st.rerun()

# File kết quả tải lên trực tiếp (hoặc ket_qua.zip đã tải về trước đó)
for name, content in list(uploaded.items()):
    if name.endswith(".zip") and not raw_name(name):
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            uploaded.update({n: z.read(n) for n in z.namelist() if n in NEEDED + OPTIONAL})
missing = [n for n in NEEDED if n not in uploaded]
try:
    if result:
        data, stores, manifest, tables = read_files(result)
    elif uploaded and not missing:
        data, stores, manifest, tables = read_files(uploaded)
    else:
        if uploaded and not raw_files:
            st.sidebar.warning("Còn thiếu: " + ", ".join(missing) + ". Đang dùng dữ liệu có sẵn.")
        real = ROOT / "outputs_real"
        folder = real if all((real / n).exists() for n in NEEDED) else ROOT / "outputs_demo"
        data, stores, manifest, tables = load_folder(str(folder))
except (KeyError, ValueError, FileNotFoundError, zipfile.BadZipFile) as error:
    st.error(f"Không đọc được dữ liệu: {error}. Hãy chạy lại `python pipeline/run.py` và tải đủ các file.")
    st.stop()

SIMULATED = data.air_store_id.astype(str).str.startswith("air_sim").any()
cfg = manifest["assumptions"]
ATTACH = cfg["attach_rate"]
LEVEL_COLS = [c for c in data.columns if re.fullmatch(r"q\d\d", c)]
LEVELS = np.array([int(c[1:]) / 100 for c in LEVEL_COLS])

info = stores.set_index("air_store_id")


def label(store):
    row = info.loc[store]
    return f"{row.air_genre_name} · {row.air_area_name} · {store[-6:]}"


with st.sidebar:
    st.header("Giả định kinh doanh")
    price = st.number_input("Giá bán một suất (VNĐ)", min_value=1000, value=int(cfg["price"]), step=5000)
    cost = st.number_input("Giá vốn một suất (VNĐ)", min_value=1000, value=int(cfg["cost"]), step=5000)
    if cost >= price:
        st.error("Giá vốn phải thấp hơn giá bán.")
        st.stop()
    q_star = (price - cost) / price
    st.caption(f"Phân vị nhập hàng q* = {q_star:.2f}. Số người xếp ca giữ theo giả định lúc chạy pipeline.")
    if not LEVELS[0] <= q_star <= LEVELS[-1]:
        st.warning(f"q* nằm ngoài khoảng {LEVELS[0]:.2f}–{LEVELS[-1]:.2f}; app dùng mức biên gần nhất.")
    st.header("Quán và ngày")
    store = st.selectbox("Quán", sorted(data.air_store_id.unique()), format_func=label)
    s = data[data.air_store_id == store].sort_values("date").reset_index(drop=True)
    day = st.selectbox("Ngày cần quyết định", list(s.date.dt.date),
                       index=min(14, len(s) - 1), format_func=lambda d: f"{d:%d/%m/%Y} ({WEEKDAYS[d.weekday()]})")


def orders(frame):
    """Số suất nên nhập = phân vị q* của kịch bản khách × tỷ lệ gọi món."""
    if abs(q_star - (cfg["price"] - cfg["cost"]) / cfg["price"]) < 1e-9:
        guests = frame.nv_guests.to_numpy()  # giá mặc định: dùng đúng số pipeline đã tính
    else:  # giá khác: nội suy trên lưới phân vị bước 0,01 (có thể lệch 1 suất)
        guests = np.array([np.interp(q_star, LEVELS, r) for r in frame[LEVEL_COLS].to_numpy()])
    return np.ceil(guests * ATTACH).astype(int)


def money(order, need):
    return cost * np.maximum(order - need, 0) + (price - cost) * np.maximum(need - order, 0)


row = s[s.date.dt.date == day].iloc[0]
suggest = int(orders(s[s.date.dt.date == day])[0])

st.title("Trợ lý nhập hàng và xếp ca")
st.caption("Tua lại kỳ test trong quá khứ: mỗi ngày chỉ dùng thông tin đã biết trước ngày đó.")
if SIMULATED:
    st.warning("Đang dùng **dữ liệu mô phỏng**. Chỉ để thử app, không dùng các con số này trong báo cáo.")


# ---------- hỏi bằng câu chữ (luật từ khóa, không dùng LLM) ----------
def plain(text):
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


INTENTS = {"order": ["nhập", "nguyên liệu", "suất"], "staff": ["người", "nhân viên", "ca trực", "xếp ca", "nhân sự"],
           "guests": ["khách", "đông", "vắng"], "risk": ["rủi ro", "khó đoán", "chắc"]}
# Dùng cả cụm "quán nhật", "món pháp"... để không nhầm với "chủ nhật", "đông nhất", "giải pháp".
GENRE_WORDS = {"izakaya": "Izakaya", "cafe": "Cafe/Sweets", "cà phê": "Cafe/Sweets", "italia": "Italian/French",
               "italian": "Italian/French", "french": "Italian/French", "dining bar": "Dining bar",
               "bar": "Bar/Cocktail", "cocktail": "Bar/Cocktail",
               **{f"{w} {c}": g for w in ["quán", "món", "đồ"]
                  for c, g in [("ý", "Italian/French"), ("pháp", "Italian/French"), ("nhật", "Japanese food")]}}
DAY_WORDS = {"thứ hai": 0, "thứ 2": 0, "thứ ba": 1, "thứ 3": 1, "thứ tư": 2, "thứ 4": 2, "thứ năm": 3, "thứ 5": 3,
             "thứ sáu": 4, "thứ 6": 4, "thứ bảy": 5, "thứ 7": 5, "chủ nhật": 6}


def has(text, word):
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def mentions(query, word):
    """So khớp có dấu; chỉ bỏ dấu khi cả câu được gõ không dấu."""
    q = unicodedata.normalize("NFC", query.lower())
    return has(q, word) or (q == plain(q) and has(q, plain(word)))


def parse(query, current_day, current_store):
    """Trả về (ý định, ngày, danh sách quán, ghi chú)."""
    t, notes = plain(query), []
    intents = [k for k, words in INTENTS.items() if any(mentions(query, w) for w in words)]
    dates = sorted(data.date.dt.date.unique())
    target = current_day
    m = re.search(r"(?<!\d)(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", t)
    if m:
        found = [d for d in dates if (d.day, d.month) == (int(m[1]), int(m[2])) and (not m[3] or d.year == int(m[3]))]
        if not found:
            return intents, None, [], [f"Ngày {m[0]} nằm ngoài kỳ {dates[0]:%d/%m/%Y} – {dates[-1]:%d/%m/%Y}."]
        target = found[0]
    elif mentions(query, "ngày mai"):
        later = [d for d in dates if d > current_day]
        if not later:
            return intents, None, [], ["Đây là ngày cuối của kỳ dữ liệu, không có ngày mai."]
        target = later[0]
    else:
        for word, weekday in DAY_WORDS.items():
            if mentions(query, word):
                found = [d for d in dates if d >= current_day and d.weekday() == weekday]
                if not found:
                    return intents, None, [], ["Không còn ngày đó trong kỳ dữ liệu."]
                target = found[0]
                break
    ids = [x for x in info.index if x[-6:].lower() in t]
    if not ids:
        genre = next((g for w, g in GENRE_WORDS.items() if mentions(query, w)), None)
        if genre:
            ids = [x for x in info.index if info.loc[x].air_genre_name == genre and x in set(data.air_store_id)]
            if not ids:
                return intents, target, [], [f"Không có quán thể loại {genre} trong dữ liệu."]
        elif any(w in t for w in ["quan nao", "nhung quan", "cac quan", "top"]):
            ids = list(data.air_store_id.unique())
        else:
            ids, notes = [current_store], ["Không thấy tên quán trong câu hỏi nên dùng quán đang chọn."]
    return intents, target, ids, notes


tab_todo, tab_ask, tab_try, tab_board, tab_eval = st.tabs(
    ["Việc cần làm", "Hỏi bằng câu chữ", "Tự quyết định", "Bảng thành tích", "Đánh giá mô hình"])

with tab_todo:
    st.subheader("Tối hôm trước")
    a, b, c = st.columns(3)
    a.metric("Khách dự báo (trung vị)", f"{row.p50_guests:.0f}")
    a.caption(f"Khoảng 80%: {row.aci_lo:.0f} – {row.aci_hi:.0f} khách")
    b.metric("Số suất nên nhập", suggest)
    c.metric("Số người xếp trước", f"{row.staff_plan:.0f}")
    st.write(f"Đã đặt bàn: {row.res_total:.0f} khách.")
    if row.holiday_flg or row.pre_off:
        st.info("Ngày lễ hoặc trước ngày nghỉ.")
    if row.high_risk:
        st.warning("Ngày khó đoán: khoảng dự báo rộng, nên có phương án dự phòng.")
    st.subheader("Sáng hôm đó")
    if st.toggle("Đã đến 10:00 sáng, xem số người cần gọi thêm", key=f"am-{store}-{day}"):
        st.metric("Số người gọi thêm", f"{row.staff_call:.0f}")

    hist = s[s.date.dt.date <= day].tail(21)
    base = alt.Chart(hist).encode(x=alt.X("date:T", title=None))
    band = base.mark_area(opacity=0.2).encode(y=alt.Y("aci_lo:Q", title="số khách"), y2="aci_hi:Q")
    mid = base.mark_line(point=True).encode(y="p50_guests:Q")
    actual = alt.Chart(hist[hist.date.dt.date < day]).mark_point(color="black", filled=True).encode(
        x="date:T", y="visitors:Q")
    st.altair_chart(band + mid + actual, width="stretch")
    st.caption("Đường: dự báo. Vùng mờ: khoảng 80%. Chấm đen: khách thật của các ngày đã qua.")

with tab_ask:
    st.write("Ví dụ: *Ngày mai nên nhập bao nhiêu và xếp mấy người?* · *Quán izakaya nào đông nhất thứ Bảy?* · "
             "*Ngày 20/03 quán nào khó đoán?*")
    query = st.text_input("Câu hỏi của bạn")
    if query:
        intents, target, ids, notes = parse(query, day, store)
        for note in notes:
            st.info(note)
        if not intents:
            st.warning("Chưa hiểu câu hỏi. Hãy nhắc tới khách, nhập hàng, số người hoặc rủi ro.")
        elif target and ids:
            found = data[(data.date.dt.date == target) & data.air_store_id.isin(ids)].copy()
            if found.empty:
                st.warning("Các quán này không có dữ liệu ngày đó (có thể nghỉ).")
            else:
                st.markdown(f"**{WEEKDAYS[target.weekday()]}, {target:%d/%m/%Y}**")
                found["Quán"] = found.air_store_id.map(label)
                found["Số suất nên nhập"] = orders(found)
                columns = ["Quán"]
                if "guests" in intents:
                    found["Khách dự báo"] = found.p50_guests.round()
                    found["Khoảng 80%"] = [f"{a:.0f} – {b:.0f}" for a, b in zip(found.aci_lo, found.aci_hi)]
                    columns += ["Khách dự báo", "Khoảng 80%"]
                if "order" in intents:
                    columns.append("Số suất nên nhập")
                if "staff" in intents:
                    found["Số người xếp trước"] = found.staff_plan.astype(int)
                    columns.append("Số người xếp trước")
                if "risk" in intents:
                    found["Khó đoán"] = np.where(found.high_risk, "Có", "Không")
                    columns.append("Khó đoán")
                if mentions(query, "vắng"):
                    found = found.sort_values("p50_guests")
                elif "risk" in intents:
                    found = found.sort_values(["high_risk", "p50_guests"], ascending=False)
                else:
                    found = found.sort_values("p50_guests", ascending=False)
                st.dataframe(found[columns].head(10), hide_index=True, width="stretch")

with tab_try:
    mine = st.slider("Bạn nhập bao nhiêu suất?", 0, max(10, suggest * 3), suggest, key=f"mine-{store}-{day}")
    lo, hi = row.aci_lo * ATTACH, row.aci_hi * ATTACH
    st.write(f"Nếu khách ở mức thấp: dư {max(mine - lo, 0):.0f} suất. Ở mức cao: thiếu {max(hi - mine, 0):.0f} suất.")
    if st.button("Sang cuối ngày: xem số khách thật", key=f"end-{store}-{day}"):
        need = row.visitors * ATTACH
        st.write(f"Khách thật: {row.visitors:.0f}. Bạn mất {money(mine, need):,.0f} VNĐ, "
                 f"làm theo mô hình mất {money(suggest, need):,.0f} VNĐ.")

with tab_board:
    scope = st.radio("Phạm vi", ["Quán đang chọn", "Tất cả quán"], horizontal=True)
    part = s if scope == "Quán đang chọn" else data
    need = part.visitors.to_numpy() * ATTACH
    saved = money(np.ceil(part.baseline_guests.to_numpy() * ATTACH), need) - money(orders(part), need)
    daily = pd.Series(saved, index=part.date).groupby(level=0).sum().cumsum()
    st.metric("Chênh lệch so với nhập theo trung bình cùng thứ (số dương là mô hình rẻ hơn)", f"{daily.iloc[-1]:,.0f} VNĐ")
    st.line_chart(daily.rename("cộng dồn (VNĐ)"))
    st.caption("So sánh này gộp hai phần lợi: dự báo tốt hơn và có dự phòng theo q*. "
               "Muốn tách riêng, xem dòng \"Cùng thứ + q*\" ở tab Đánh giá mô hình.")

with tab_eval:
    st.write(f"Mô hình được chọn theo validation: **{manifest['chosen']}**. Các bảng dưới dùng giá lúc chạy pipeline.")
    titles = {"19_summary.csv": "Cách cũ và cách mới", "11_policies.csv": "Các chính sách nhập hàng",
              "20_morning_staff.csv": "Các cách xếp ca", "07_validation.csv": "Validation", "08_test.csv": "Test"}
    for name, title in titles.items():
        if name in tables:
            st.subheader(title)
            st.dataframe(tables[name], width="stretch")
