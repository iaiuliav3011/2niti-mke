import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Геометрически нелинейный расчёт 2 нитей (3D, КЭ 310)", layout="wide")
st.title("Геометрически нелинейный расчёт двух нитей под углом 90° (физически линейный материал)")


def build_two_cables_3d_mesh(
    len_1_m: float,
    len_2_m: float,
    z_mid_m: float,
    slope_1_deg: float,
    slope_2_deg: float,
    plan_angle_deg: float,
    n_seg_1: int,
    n_seg_2: int,
    slack_ratio: float = 1.0,
):
    """Формирует 3D-узлы и элементы двух нитей, сходящихся в (0, 0, z_mid) под углом plan_angle_deg в плане."""
    phi = np.deg2rad(plan_angle_deg)
    dir_1 = np.array([1.0, 0.0], dtype=float)
    dir_2 = np.array([np.cos(phi), np.sin(phi)], dtype=float)

    z_sup_1 = z_mid_m + len_1_m * np.tan(np.deg2rad(slope_1_deg))
    z_sup_2 = z_mid_m + len_2_m * np.tan(np.deg2rad(slope_2_deg))

    nodes = [{
        "Узел": 0,
        "X, м": 0.0,
        "Y, м": 0.0,
        "Z, м": float(z_mid_m),
        "Опора X": False,
        "Опора Y": False,
        "Опора Z": False,
    }]

    for i in range(1, n_seg_1 + 1):
        t = i / n_seg_1
        is_sup = i == n_seg_1
        nodes.append({
            "Узел": i,
            "X, м": float(t * len_1_m * dir_1[0]),
            "Y, м": float(t * len_1_m * dir_1[1]),
            "Z, м": float(z_mid_m + t * (z_sup_1 - z_mid_m)),
            "Опора X": is_sup,
            "Опора Y": is_sup,
            "Опора Z": is_sup,
        })

    for j in range(1, n_seg_2 + 1):
        t = j / n_seg_2
        nid = n_seg_1 + j
        is_sup = j == n_seg_2
        nodes.append({
            "Узел": nid,
            "X, м": float(t * len_2_m * dir_2[0]),
            "Y, м": float(t * len_2_m * dir_2[1]),
            "Z, м": float(z_mid_m + t * (z_sup_2 - z_mid_m)),
            "Опора X": is_sup,
            "Опора Y": is_sup,
            "Опора Z": is_sup,
        })

    coords = np.array([[n["X, м"], n["Y, м"], n["Z, м"]] for n in nodes], dtype=float)
    elems = []
    el_id = 1

    prev = 0
    for i in range(1, n_seg_1 + 1):
        L_geom = float(np.linalg.norm(coords[i] - coords[prev]))
        elems.append({
            "Элемент": el_id,
            "Нить": "Нить 1",
            "Узел 1": prev,
            "Узел 2": i,
            "L0, м": L_geom * slack_ratio,
        })
        prev = i
        el_id += 1

    prev = 0
    for j in range(1, n_seg_2 + 1):
        nid = n_seg_1 + j
        L_geom = float(np.linalg.norm(coords[nid] - coords[prev]))
        elems.append({
            "Элемент": el_id,
            "Нить": "Нить 2",
            "Узел 1": prev,
            "Узел 2": nid,
            "L0, м": L_geom * slack_ratio,
        })
        prev = nid
        el_id += 1

    return pd.DataFrame(nodes), pd.DataFrame(elems)


def build_nodal_loads_3d(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    q1_kn_m: float,
    q2_kn_m: float,
    P_mid_z_kn: float,
    proj_horizontal: bool = True,
):
    """Собирает 3D-вектор узловых нагрузок (кН) по X, Y и Z."""
    n_nodes = len(nodes_df)
    F = np.zeros(3 * n_nodes, dtype=float)
    coords = nodes_df[["X, м", "Y, м", "Z, м"]].to_numpy(dtype=float)

    for _, er in elems_df.iterrows():
        u1 = int(er["Узел 1"])
        u2 = int(er["Узел 2"])
        q_val = q1_kn_m if er["Нить"] == "Нить 1" else q2_kn_m
        if proj_horizontal:
            base_len = float(np.linalg.norm(coords[u2, :2] - coords[u1, :2]))
        else:
            base_len = float(np.linalg.norm(coords[u2] - coords[u1]))
        fz_el = -q_val * base_len
        F[3 * u1 + 2] += 0.5 * fz_el
        F[3 * u2 + 2] += 0.5 * fz_el

    F[2] -= P_mid_z_kn
    return F


def solve_geom_nonlinear_3d(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    F_total: np.ndarray,
    EA_kn: float,
    A_cm2_for_sigma=None,
    tension_only: bool = True,
    n_load_steps: int = 20,
    max_iter: int = 80,
    tol: float = 1e-7,
):
    """3D геометрически нелинейный расчёт методом Ньютона — Рафсона при EF = const."""
    n_nodes = len(nodes_df)
    ndof = 3 * n_nodes
    X0 = nodes_df[["X, м", "Y, м", "Z, м"]].to_numpy(dtype=float)

    fixed_dofs = set()
    for idx, r in nodes_df.iterrows():
        if bool(r["Опора X"]):
            fixed_dofs.add(3 * idx)
        if bool(r["Опора Y"]):
            fixed_dofs.add(3 * idx + 1)
        if bool(r["Опора Z"]):
            fixed_dofs.add(3 * idx + 2)
    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

    u = np.zeros(ndof, dtype=float)
    I3 = np.eye(3)

    u1_arr = elems_df["Узел 1"].to_numpy(dtype=int)
    u2_arr = elems_df["Узел 2"].to_numpy(dtype=int)
    L0_arr = elems_df["L0, м"].to_numpy(dtype=float)

    converged_steps = 0
    last_res_norm = 0.0

    for step in range(1, n_load_steps + 1):
        lam = step / n_load_steps
        F_ext = lam * F_total

        for _ in range(max_iter):
            coords_cur = X0 + u.reshape((n_nodes, 3))
            F_int = np.zeros(ndof, dtype=float)
            Kt = np.zeros((ndof, ndof), dtype=float)

            for idx in range(len(elems_df)):
                i1 = u1_arr[idx]
                i2 = u2_arr[idx]
                L0 = L0_arr[idx]
                dx = coords_cur[i2] - coords_cur[i1]
                l_cur = float(np.linalg.norm(dx))
                if l_cur < 1e-9:
                    continue

                n_vec = dx / l_cur
                eps = (l_cur - L0) / L0
                N_kn = EA_kn * eps

                if tension_only and N_kn < 0.0:
                    N_kn = 0.0
                    ea_eff = EA_kn * 1e-6
                else:
                    ea_eff = EA_kn

                f_el = N_kn * n_vec
                d1 = slice(3 * i1, 3 * i1 + 3)
                d2 = slice(3 * i2, 3 * i2 + 3)
                F_int[d1] -= f_el
                F_int[d2] += f_el

                nn = np.outer(n_vec, n_vec)
                k_mat = (ea_eff / L0) * nn
                k_geom = (N_kn / l_cur) * (I3 - nn) if N_kn > 0.0 else np.zeros((3, 3))
                k_e = k_mat + k_geom

                Kt[d1, d1] += k_e
                Kt[d1, d2] -= k_e
                Kt[d2, d1] -= k_e
                Kt[d2, d2] += k_e

            R = F_ext - F_int
            R_free = R[free_dofs]
            last_res_norm = float(np.linalg.norm(R_free))
            ref_scale = max(1.0, float(np.linalg.norm(F_ext[free_dofs])))
            if last_res_norm <= tol * ref_scale:
                break

            Kt_ff = Kt[np.ix_(free_dofs, free_dofs)] + 1e-6 * np.eye(len(free_dofs))
            du_free = np.linalg.solve(Kt_ff, R_free)
            u[free_dofs] += du_free

        converged_steps = step

    coords_def = X0 + u.reshape((n_nodes, 3))
    rows = []
    for _, er in elems_df.iterrows():
        i1 = int(er["Узел 1"])
        i2 = int(er["Узел 2"])
        L0 = float(er["L0, м"])
        l_cur = float(np.linalg.norm(coords_def[i2] - coords_def[i1]))
        eps = (l_cur - L0) / L0
        N_kn = EA_kn * eps
        if tension_only and N_kn < 0.0:
            N_kn = 0.0
        sigma_mpa = (
            (N_kn * 10.0) / A_cm2_for_sigma
            if (A_cm2_for_sigma is not None and A_cm2_for_sigma > 0)
            else np.nan
        )
        rows.append({
            "Элемент": int(er["Элемент"]),
            "Нить": er["Нить"],
            "Узел 1": i1,
            "Узел 2": i2,
            "L0, м": round(L0, 4),
            "L деф., м": round(l_cur, 4),
            "ε = (L - L0)/L0": round(eps, 6),
            "Усилие N, кН": round(N_kn, 3),
            "Напряжение σ = E·ε, МПа": round(sigma_mpa, 2) if not np.isnan(sigma_mpa) else None,
        })

    return u, coords_def, pd.DataFrame(rows), converged_steps, last_res_norm


with st.sidebar:
    st.header("1. 3D-геометрия двух нитей")
    plan_angle = st.number_input("Угол между нитями в плане (X–Y), град:", 5.0, 180.0, 90.0, 1.0)
    len_1 = st.number_input("Горизонтальная длина нити 1, м:", 1.0, 200.0, 12.0, 0.5)
    len_2 = st.number_input("Горизонтальная длина нити 2, м:", 1.0, 200.0, 18.0, 0.5)
    slope_1 = st.number_input("Угол наклона нити 1 к горизонту, град:", 0.0, 80.0, 15.0, 1.0)
    slope_2 = st.number_input("Угол наклона нити 2 к горизонту, град:", 0.0, 80.0, 15.0, 1.0)
    z_mid = st.number_input("Отметка общего нижнего узла Z, м:", -50.0, 100.0, 0.0, 0.5)
    n_seg_1 = st.slider("Число участков нити 1:", 2, 40, 14)
    n_seg_2 = st.slider("Число участков нити 2:", 2, 40, 18)
    slack_ratio = st.number_input("Коэф. начальной длины L0 / L_геом:", 0.950, 1.050, 1.000, 0.001, format="%.3f")

    st.header("2. Способ задания жёсткости нити")
    stiff_mode = st.radio(
        "Способ задания сечения:",
        ["Численное (как КЭ 310: EF, q)", "Сортамент (E и профиль / A)"],
        index=0,
    )

    if stiff_mode == "Численное (как КЭ 310: EF, q)":
        EA_kn = st.number_input(
            "Продольная жёсткость EF, кН:",
            min_value=1e-6,
            max_value=1e9,
            value=200.0,
            step=10.0,
            format="%.4f",
        )
        q_self = st.number_input(
            "Собственный вес нити q (вдоль длины), кН/м:",
            min_value=0.0,
            max_value=100.0,
            value=1e-6,
            step=1e-6,
            format="%.6g",
        )
        A_cm2_for_sigma = None
    else:
        E_mpa = st.number_input("Модуль упругости E, МПа:", 1000.0, 300000.0, 160000.0, 1000.0)
        catalog_pairs = []
        try:
            from sortament_db import get_full_sortament

            def _collect(prefix, obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        _collect(f"{prefix}: {k}" if prefix else str(k), v)
                elif isinstance(obj, (list, tuple)) and len(obj) >= 1:
                    try:
                        a_val = float(obj[0])
                        if a_val > 0:
                            catalog_pairs.append((prefix, a_val))
                    except (ValueError, TypeError):
                        pass

            _collect("", get_full_sortament())
        except Exception:
            pass

        if catalog_pairs:
            prof_names = [p[0] for p in catalog_pairs]
            prof_map = dict(catalog_pairs)
            sel_prof = st.selectbox("Профиль из сортамента:", prof_names, index=0)
            A_cm2 = float(prof_map[sel_prof])
            st.caption(f"Площадь сечения по сортаменту: A = {A_cm2:.2f} см²")
        else:
            A_cm2 = st.number_input("Площадь сечения одной нити A, см²:", 0.1, 500.0, 5.0, 0.5)

        EA_kn = (E_mpa * 1e3) * (A_cm2 * 1e-4)
        q_self = A_cm2 * 7850.0 * 9.81 * 1e-7
        A_cm2_for_sigma = A_cm2
        st.caption(f"Расчётная жёсткость: EF = {EA_kn:.2f} кН, собственный вес q = {q_self:.6g} кН/м")

    tension_only = st.checkbox("Нити работают только на растяжение (N ≥ 0)", value=True)

    st.header("3. Внешние нагрузки и шаги расчёта")
    q_1 = st.number_input("Нагрузка на нить 1, кН/м:", 0.0, 500.0, 5.0, 0.5)
    q_2 = st.number_input("Нагрузка на нить 2, кН/м:", 0.0, 500.0, 5.0, 0.5)
    proj_horiz = st.checkbox("Нагрузка задана на горизонтальную проекцию", value=True)
    P_mid = st.number_input("Сосредоточенная сила в общем узле 0 Pz, кН:", 0.0, 2000.0, 0.0, 1.0)
    n_steps = st.slider("Число шагов нагружения:", 5, 60, 20)

nodes_df, elems_df = build_two_cables_3d_mesh(
    len_1, len_2, z_mid, slope_1, slope_2, plan_angle, n_seg_1, n_seg_2, slack_ratio
)
F_ext_user = build_nodal_loads_3d(nodes_df, elems_df, q_1, q_2, P_mid, proj_horiz)
F_self = build_nodal_loads_3d(nodes_df, elems_df, q_self, q_self, 0.0, proj_horizontal=False)
F_total = F_ext_user + F_self

U_vec, coords_def, elem_res, n_done, res_norm = solve_geom_nonlinear_3d(
    nodes_df,
    elems_df,
    F_total,
    EA_kn=EA_kn,
    A_cm2_for_sigma=A_cm2_for_sigma,
    tension_only=tension_only,
    n_load_steps=n_steps,
)

disp_3d = U_vec.reshape((-1, 3))
n_max_1 = elem_res.loc[elem_res["Нить"] == "Нить 1", "Усилие N, кН"].max()
n_max_2 = elem_res.loc[elem_res["Нить"] == "Нить 2", "Усилие N, кН"].max()
sig_val = elem_res["Напряжение σ = E·ε, МПа"].dropna()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Макс. N (нить 1)", f"{n_max_1:.2f} кН")
m2.metric("Макс. N (нить 2)", f"{n_max_2:.2f} кН")
m3.metric("Макс. напряжение σ", f"{sig_val.max():.1f} МПа" if not sig_val.empty else "— (задано EF)")
m4.metric(
    "Смещение узла 0 (ux / uy / uz)",
    f"{disp_3d[0, 0] * 1000.0:.1f} / {disp_3d[0, 1] * 1000.0:.1f} / {disp_3d[0, 2] * 1000.0:.1f} мм",
)

X0 = nodes_df[["X, м", "Y, м", "Z, м"]].to_numpy(dtype=float)
idx_c1 = [0] + list(range(1, n_seg_1 + 1))
idx_c2 = [0] + list(range(n_seg_1 + 1, n_seg_1 + n_seg_2 + 1))
sup_idx = [n_seg_1, n_seg_1 + n_seg_2]

fig = go.Figure()
for label, seq, col in [("Нить 1", idx_c1, "royalblue"), ("Нить 2", idx_c2, "seagreen")]:
    fig.add_trace(go.Scatter3d(
        x=X0[seq, 0],
        y=X0[seq, 1],
        z=X0[seq, 2],
        mode="lines",
        name=f"{label} (исх.)",
        line=dict(color="lightgray", width=3, dash="dash"),
    ))
    fig.add_trace(go.Scatter3d(
        x=coords_def[seq, 0],
        y=coords_def[seq, 1],
        z=coords_def[seq, 2],
        mode="lines+markers",
        name=f"{label} (деф.)",
        line=dict(color=col, width=5),
        marker=dict(size=3, color=col),
    ))

fig.add_trace(go.Scatter3d(
    x=X0[sup_idx, 0],
    y=X0[sup_idx, 1],
    z=X0[sup_idx, 2],
    mode="markers",
    name="Опоры (X, Y, Z)",
    marker=dict(symbol="diamond", size=7, color="crimson"),
))
fig.update_layout(
    scene=dict(xaxis_title="X, м", yaxis_title="Y, м", zaxis_title="Z, м", aspectmode="data"),
    height=480,
    margin=dict(l=10, r=10, t=10, b=10),
)
st.plotly_chart(fig, use_container_width=True)
st.caption(
    f"Угол между нитями в плане: {plan_angle:.1f}°, EF = {EA_kn:.2f} кН. "
    f"Выполнено шагов: {n_done}/{n_steps}, норма невязки: {res_norm:.2e} кН. "
    "Закон материала: σ = E·ε (физически линейный)."
)

node_table = pd.DataFrame({
    "Узел": nodes_df["Узел"].astype(int),
    "X0, м": nodes_df["X, м"].round(3),
    "Y0, м": nodes_df["Y, м"].round(3),
    "Z0, м": nodes_df["Z, м"].round(3),
    "ux, мм": (disp_3d[:, 0] * 1000.0).round(2),
    "uy, мм": (disp_3d[:, 1] * 1000.0).round(2),
    "uz, мм": (disp_3d[:, 2] * 1000.0).round(2),
})

t1, t2 = st.tabs(["Усилия и напряжения в участках нитей", "Перемещения узлов"])
with t1:
    st.dataframe(elem_res, use_container_width=True, hide_index=True)
with t2:
    st.dataframe(node_table, use_container_width=True, hide_index=True)

buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as writer:
    elem_res.to_excel(writer, sheet_name="Элементы", index=False)
    node_table.to_excel(writer, sheet_name="Узлы", index=False)
st.download_button(
    "Скачать результаты (.xlsx)",
    data=buf.getvalue(),
    file_name="two_cables_3d_ke310.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)


