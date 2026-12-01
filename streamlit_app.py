"""Longitudinal chest X-ray change detection - Streamlit web demo.

Upload a patient's prior and current chest X-ray; the trained Siamese model returns, for 14 findings,
whether each is absent, new, resolved or persistent, plus a Grad-CAM heatmap and a short report.
Research demo only - not for clinical use.
"""
import os, json, math
import numpy as np
import pandas as pd
import cv2
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
import streamlit as st

st.set_page_config(page_title="Chest X-ray Change Detection", page_icon="🫁", layout="wide")

# ---------------- settings (must match the training notebook) ----------------
S = 256
FINDINGS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
            "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
CHANGE = ["absent", "new", "resolved", "persistent"]
NF, NC = len(FINDINGS), len(CHANGE)
MODEL_PATH = os.environ.get("MODEL_PATH", "siamese_seed42.pt")
# Where the trained model is downloaded from if siamese_seed42.pt is not in the repo:
MODEL_URL = "https://huggingface.co/malak890/cxr-model/resolve/main/siamese_seed42.pt"
MC_SAMPLES = 20

# Values from the evaluation run. config.json (exported from the notebook) overrides them if present.
CONFIG = {"temperature": 0.60, "thresholds": {f: 0.5 for f in FINDINGS}, "refer_uncertainty": None}
if os.path.exists("config.json"):
    CONFIG.update(json.load(open("config.json")))
TEMPERATURE = float(CONFIG["temperature"])
THRESHOLDS = CONFIG["thresholds"]
REFER_UNC = CONFIG["refer_uncertainty"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- model (same architecture as the notebook) ----------------
class SiameseChange(nn.Module):
    def __init__(self, p_drop=0.3):
        super().__init__()
        self.encoder = torchvision.models.densenet121(weights=None).features
        d = 1024
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * d, 512), nn.ReLU(inplace=True),
                                  nn.Dropout(p_drop), nn.Linear(512, NF * NC))
        self.aux = nn.Linear(d, NF)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def fmap(self, x):
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        return F.relu(self.encoder(x))

    @staticmethod
    def pool(m):
        return F.adaptive_avg_pool2d(m, 1).flatten(1)

    def head_fwd(self, fa, fb):
        return self.head(torch.cat([fa, fb, fb - fa, fa * fb], 1)).view(-1, NF, NC)


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        torch.hub.download_url_to_file(MODEL_URL, MODEL_PATH)
    m = SiameseChange()
    m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    return m.to(device).eval()


model = load_model()


# ---------------- preprocessing (same as the notebook) ----------------
def load_gray(data):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError("Could not read the image. Please upload a PNG or JPG chest X-ray.")
    return cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def ncc(a, b):
    m = slice(S // 8, S - S // 8)
    a, b = a[m, m].ravel(), b[m, m].ravel()
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-8))


def warp(prior, W):
    return cv2.warpAffine(prior, W, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def align(a, b):
    """ECC affine registration of the prior scan onto the current scan."""
    W = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
        _, W = cv2.findTransformECC(b, a, W, cv2.MOTION_AFFINE, crit, None, 5)
        sx, sy = np.linalg.norm(W[:, 0]), np.linalg.norm(W[:, 1])
        rot = abs(math.degrees(math.atan2(W[1, 0], W[0, 0])))
        if max(abs(sx - 1), abs(sy - 1)) > 0.25 or rot > 15 or np.abs(W[:, 2]).max() > 0.2 * S:
            W = np.eye(2, 3, dtype=np.float32)
    except cv2.error:
        W = np.eye(2, 3, dtype=np.float32)
    aw = warp(a, W)
    return aw, ncc(a, b), ncc(aw, b)


# ---------------- prediction ----------------
def temp_scale(P, t):
    z = np.log(P + 1e-9) / t
    z -= z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x))[None, None].to(device)


@torch.no_grad()
def predict(a, b):
    fa, fb = model.pool(model.fmap(tensor(a))), model.pool(model.fmap(tensor(b)))
    model.head.train()                                   # Monte Carlo dropout
    Ps = np.stack([model.head_fwd(fa, fb).softmax(-1)[0].cpu().numpy() for _ in range(MC_SAMPLES)])
    model.eval()
    P = temp_scale(Ps, TEMPERATURE).mean(0)              # [NF, NC]
    uncertainty = float(-(P * np.log(P + 1e-9)).sum())   # summed predictive entropy
    return P, uncertainty


def gradcam(a, b, f, k, which):
    model.eval()
    with torch.enable_grad():
        ma, mb = model.fmap(tensor(a)), model.fmap(tensor(b))
        target = mb if which == "current" else ma
        target.retain_grad()
        score = model.head_fwd(model.pool(ma), model.pool(mb))[0, f, k]
        model.zero_grad(); score.backward()
        raw = (target.grad.mean((2, 3), keepdim=True) * target).sum(1)[0]
    cam = F.relu(raw)
    if cam.max() <= 0:
        cam = raw - raw.min()
    cam = cv2.resize(cam.detach().cpu().numpy(), (S, S), interpolation=cv2.INTER_LINEAR)
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay(gray, cam):
    rgb = cv2.cvtColor((gray * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return (0.6 * rgb + 0.4 * heat).astype(np.uint8)


def name(f):
    return f.replace("_", " ").lower()


def run(prior_path, current_path):
    if not prior_path or not current_path:
        raise ValueError("Please upload both the prior and the current X-ray.")
    a, b = load_gray(prior_path), load_gray(current_path)
    a_al, ncc_before, ncc_after = align(a, b)
    P, unc = predict(a_al, b)

    rows, changes, persistent = [], [], []
    for fi, f in enumerate(FINDINGS):
        pch = P[fi, 1] + P[fi, 2]
        rows.append([name(f).capitalize(), CHANGE[int(P[fi].argmax())]] + [round(float(p), 3) for p in P[fi]] + [round(float(pch), 3)])
        if pch >= THRESHOLDS.get(f, 0.5):
            changes.append((pch, fi, 1 if P[fi, 1] >= P[fi, 2] else 2))
        elif P[fi].argmax() == 3:
            persistent.append((P[fi, 3], fi))
    changes.sort(reverse=True)

    lines = [f"- **{'New' if k == 1 else 'Resolved'} {name(FINDINGS[fi])}** compared with the previous scan "
             f"(P(change) {pch:.2f})" for pch, fi, k in changes[:3]]
    lines += [f"- Persistent {name(FINDINGS[fi])} (P {p:.2f})" for p, fi in sorted(persistent, reverse=True)[:2]]
    if not lines:
        lines = ["- No change detected in the 14 tracked findings."]
    refer = REFER_UNC is not None and unc > REFER_UNC
    if refer:
        lines.append("- ⚠️ **Uncertain prediction: refer to a radiologist.**")

    if changes:
        _, fi, k = changes[0]
        which = "current" if k == 1 else "prior"
        cam_img = overlay(b if which == "current" else a_al, gradcam(a_al, b, fi, k, which))
        cam_note = f"Grad-CAM for **{CHANGE[k]} {name(FINDINGS[fi])}**, shown on the {which} scan."
    else:
        cam_img = (np.stack([b] * 3, -1) * 255).astype(np.uint8)
        cam_note = "No change predicted, so no heatmap."

    report = ("### Comparison report\n" + "\n".join(lines) +
              f"\n\n{cam_note}\n\n"
              f"Alignment similarity (NCC): {ncc_before:.2f} → {ncc_after:.2f} · "
              f"Uncertainty: {unc:.2f}" + (" (above referral threshold)" if refer else "") +
              "\n\n*Research demo trained on NIH ChestX-ray14 - not for clinical use.*")
    status = []
    changed = {fi: k for _, fi, k in changes}
    for fi in range(NF):
        if fi in changed:
            status.append(CHANGE[changed[fi]])
        elif P[fi].argmax() == 3:
            status.append("persistent")
        else:
            status.append("–")
    summary = ", ".join(f"{CHANGE[k]} {name(FINDINGS[fi])}" for _, fi, k in changes[:3]) or "no change"
    info = {"status": status, "refer": refer, "summary": summary}
    return (a_al * 255).astype(np.uint8), cam_img, report, rows, info



# ---------------- interface ----------------
COLS = ["Finding", "Prediction", "P(absent)", "P(new)", "P(resolved)", "P(persistent)", "P(change)"]
st.title("Longitudinal Chest X-ray Change Detection")
st.write("Upload frontal chest X-rays (PNG or JPG) of the same patient. The model aligns each pair of consecutive scans "
         "and reports, for 14 findings, whether each is new, resolved, persistent or absent.")

tab_pair, tab_series = st.tabs(["Two scans", "Series of scans (2 or more)"])

with tab_pair:
    c1, c2 = st.columns(2)
    prior_file = c1.file_uploader("Prior X-ray (earlier scan)", type=["png", "jpg", "jpeg"])
    current_file = c2.file_uploader("Current X-ray (latest scan)", type=["png", "jpg", "jpeg"])
    if prior_file:
        c1.image(prior_file, use_container_width=True)
    if current_file:
        c2.image(current_file, use_container_width=True)

    if st.button("Compare scans", type="primary", disabled=not (prior_file and current_file)):
        try:
            with st.spinner("Aligning scans and running the model..."):
                aligned, cam_img, report, rows, _ = run(prior_file.getvalue(), current_file.getvalue())
        except ValueError as e:
            st.error(str(e)); st.stop()
        o1, o2 = st.columns(2)
        o1.image(aligned, caption="Prior scan aligned to current", use_container_width=True)
        o2.image(cam_img, caption="Grad-CAM: region behind the top prediction", use_container_width=True)
        st.markdown(report)
        st.dataframe(pd.DataFrame(rows, columns=COLS), hide_index=True, use_container_width=True)

with tab_series:
    st.write("Upload **all scans of one patient**, then set their order in time (1 = earliest scan). "
             "Each scan is compared with the one before it.")
    uploaded = st.file_uploader("Scans of one patient", type=["png", "jpg", "jpeg"], accept_multiple_files=True, key="series")
    files, order_ok = [], True
    if uploaded:
        by_name = {f.name: f for f in uploaded}
        if len(by_name) < len(uploaded):
            st.warning("Two files have the same name; please rename one so each scan can be told apart.")
        names = sorted(by_name)                              # starting guess: alphabetical
        st.write("**Order of scans** - edit the numbers if the suggested order is wrong (1 = earliest):")
        edited = st.data_editor(pd.DataFrame({"Order": range(1, len(names) + 1), "File": names}),
                                hide_index=True, disabled=["File"], key="order_" + "|".join(names),
                                column_config={"Order": st.column_config.NumberColumn(min_value=1, step=1, required=True)})
        if edited["Order"].duplicated().any():
            st.error("Each scan needs a different order number."); order_ok = False
        files = [by_name[n] for n in edited.sort_values("Order", kind="stable")["File"]]
        st.caption("Order used: " + "  →  ".join(f.name for f in files))
        thumbs = st.columns(min(len(files), 6))
        for i, f in enumerate(files[:6]):
            thumbs[i].image(f, caption=f"Scan {i + 1}", use_container_width=True)

    if st.button("Analyse series", type="primary", disabled=len(files) < 2 or not order_ok):
        results = []
        bar = st.progress(0.0, text="Comparing consecutive scans...")
        try:
            for i in range(len(files) - 1):
                results.append(run(files[i].getvalue(), files[i + 1].getvalue()))
                bar.progress((i + 1) / (len(files) - 1), text=f"Compared scan {i + 1} → {i + 2}")
        except ValueError as e:
            st.error(str(e)); st.stop()
        bar.empty()

        st.subheader("Timeline")
        st.dataframe(pd.DataFrame([{"Step": f"Scan {i + 1} → {i + 2}",
                                    "Files": f"{files[i].name} → {files[i + 1].name}",
                                    "What changed": r[4]["summary"],
                                    "Referral": "⚠️ uncertain, refer" if r[4]["refer"] else ""}
                                   for i, r in enumerate(results)]), hide_index=True, use_container_width=True)

        st.subheader("Course of each finding")
        traj = {f"Scan {i + 1} → {i + 2}": [r[4]["status"][fi] for fi in range(NF)] for i, r in enumerate(results)}
        traj = pd.DataFrame(traj, index=[name(f).capitalize() for f in FINDINGS])
        traj = traj[(traj != "–").any(axis=1)]
        if len(traj):
            st.dataframe(traj, use_container_width=True)
        else:
            st.write("No finding was predicted as new, resolved or persistent at any step.")

        st.subheader("Details per step")
        for i, (aligned, cam_img, report, rows, info) in enumerate(results):
            with st.expander(f"Scan {i + 1} → {i + 2}: {info['summary']}"):
                d1, d2 = st.columns(2)
                d1.image(aligned, caption="Prior scan aligned to current", use_container_width=True)
                d2.image(cam_img, caption="Grad-CAM: region behind the top prediction", use_container_width=True)
                st.markdown(report)
                st.dataframe(pd.DataFrame(rows, columns=COLS), hide_index=True, use_container_width=True)
