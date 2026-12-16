import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Геометрически нелинейный расчёт 2 нитей (2D)", layout="wide")
st.title("Геометрически нелинейный расчёт двух нитей в 2D (X–Z)")

ROPE_SORTAMENT = {
    "Канат ЛК-Р Ø11.0 мм ГОСТ 2688-80 (A = 0.46 см²)": (0.46, 130000.0, 0.0044),
    "Канат ЛК-Р Ø15.0 мм ГОСТ 2688-80 (A = 0.86 см²)": (0.86, 130000.0, 0.0082),
    "Канат ЛК-Р Ø19.5 мм ГОСТ 2688-80 (A = 1.45 см²)": (1.45, 130000.0, 0.0138),
    "Канат ЛК-Р Ø24.0 мм ГОСТ 2688-80 (A = 2.20 см²)": (2.20, 130000.0, 0.0210),
    "Канат ЛК-РО Ø28.0 мм ГОСТ 7668-80 (A = 3.12 см²)": (3.12, 135000.0, 0.0298),
    "Канат ЛК-РО Ø33.0 мм ГОСТ 7668-80 (A = 4.33 см²)": (4.33, 135000.0, 0.0414),
    "Канат ЛК-РО Ø39.5 мм ГОСТ 7668-80 (A = 6.20 см²)": (6.20, 135000.0, 0.0593),
    "Канат ТК Ø13.0 мм ГОСТ 3077-80 (A = 0.65 см²)": (0.65, 140000.0, 0.0061),
    "Канат спиральный Ø21.0 мм ГОСТ 3063-80 (A = 2.65 см²)": (2.65, 160000.0, 0.0225),
    "Канат спиральный Ø30.0 мм ГОСТ 3063-80 (A = 5.40 см²)": (5.40, 160000.0, 0.0458),
}

def load_rope_catalog():
    """Собирает сортамент канатов (встроенный ГОСТ + записи из sortament_db.py при наличии)."""
    catalog = dict(ROPE_SORTAMENT)
    try:
        from sortament_db import get_full_sortament

        def _collect(prefix, obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    _collect(f"{prefix}: {k}" if prefix else str(k), v)
            elif isinstance(obj, (list, tuple)) and len(obj) >= 1:
                try:
                    a_val = float(obj[0])
                    if a_val > 0 and prefix not in catalog:
                        q_est = a_val * 7850.0 * 9.81 * 1e-7
                        catalog[prefix] = (a_val, 160000.0, q_est)
                except (ValueError, TypeError):
                    pass

        _collect("", get_full_sortament())
    except Exception:
        pass
    return catalog

def build_two_cables_2d_mesh(
    len_left_m: float,
    len_right_m: float,
    angle_between_deg: float,
    n_seg_left: int,
    n_seg_right: int,
    left_dofs: dict,
    right_dofs: dict,
):
    """Формирует плоскую 2D-схему (X–Z) двух нитей с общим узлом в (0, 0) и 6 степенями свободы на опорах."""
    half_rad = np.deg2rad(0.5 * angle_between_deg)
    sin_a = float(np.sin(half_rad))
    cos_a = float(np.cos(half_rad))

    nodes = []
    for i in range(n_seg_left, 0, -1):
        s = (i / n_seg_left) * len_left_m
        is_sup = i == n_seg_left
        nodes.append({
            "Узел": len(nodes),
            "X, м": -s * sin_a,
            "Z, м": s * cos_a,
            "X": bool(left_dofs["X"]) if is_sup else False,
            "Y": bool(left_dofs["Y"]) if is_sup else True,
            "Z": bool(left_dofs["Z"]) if is_sup else False,
            "UX": bool(left_dofs["UX"]) if is_sup else False,
            "UY": bool(left_dofs["UY"]) if is_sup else False,
            "UZ": bool(left_dofs["UZ"]) if is_sup else False,
        })

    mid_id = len(nodes)
    nodes.append({
        "Узел": mid_id,
        "X, м": 0.0,
        "Z, м": 0.0,
        "X": False,
        "Y": True,
        "Z": False,
        "UX": False,
        "UY": False,
        "UZ": False,
    })

    for j in range(1, n_seg_right + 1):
        s = (j / n_seg_right) * len_right_m
        is_sup = j == n_seg_right
        nodes.append({
            "Узел": len(nodes),
            "X, м": s * sin_a,
            "Z, м": s * cos_a,
            "X": bool(right_dofs["X"]) if is_sup else False,
            "Y": bool(right_dofs["Y"]) if is_sup else True,
            "Z": bool(right_dofs["Z"]) if is_sup else False,
            "UX": bool(right_dofs["UX"]) if is_sup else False,
            "UY": bool(right_dofs["UY"]) if is_sup else False,
            "UZ": bool(right_dofs["UZ"]) if is_sup else False,
        })

    coords = np.array([[n["X, м"], n["Z, м"]] for n in nodes], dtype=float)
    elems = []
    for idx in range(len(nodes) - 1):
        L_geom = float(np.linalg.norm(coords[idx + 1] - coords[idx]))
        cable_name = "Нить 1 (левая)" if idx < mid_id else "Нить 2 (правая)"
        elems.append({
            "Элемент": idx + 1,
            "Нить": cable_name,
            "Узел 1": idx,
            "Узел 2": idx + 1,
            "L0, м": L_geom,
        })

    return pd.DataFrame(nodes), pd.DataFrame(elems), mid_id

def build_nodal_loads_2d(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    q_left_kn_m: float,
    q_right_kn_m: float,
    q_self_kn_m: float,
    P_mid_x_kn: float,
    P_mid_z_kn: float,
    mid_id: int,
    proj_horizontal: bool = True,
):
    """Собирает 2D-вектор узловых нагрузок (кН) по X и Z."""
    n_nodes = len(nodes_df)
    F = np.zeros(2 * n_nodes, dtype=float)
    coords = nodes_df[["X, м", "Z, м"]].to_numpy(dtype=float)

    for _, er in elems_df.iterrows():
        u1 = int(er["Узел 1"])
        u2 = int(er["Узел 2"])
        l_seg = float(np.linalg.norm(coords[u2] - coords[u1]))
        base_len = abs(coords[u2, 0] - coords[u1, 0]) if proj_horizontal else l_seg
        q_dist = q_left_kn_m if er["Нить"] == "Нить 1 (левая)" else q_right_kn_m

        fz_el = -q_dist * base_len - q_self_kn_m * l_seg
        F[2 * u1 + 1] += 0.5 * fz_el
        F[2 * u2 + 1] += 0.5 * fz_el

    F[2 * mid_id] += P_mid_x_kn
    F[2 * mid_id + 1] -= P_mid_z_kn
    return F

def solve_geom_nonlinear_2d(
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
    """2D геометрически нелинейный расчёт методом Ньютона — Рафсона при EF = const."""
    n_nodes = len(nodes_df)
    ndof = 2 * n_nodes
    X0 = nodes_df[["X, м", "Z, м"]].to_numpy(dtype=float)

    fixed_dofs = set()
    for idx, r in nodes_df.iterrows():
        if bool(r["X"]):
            fixed_dofs.add(2 * idx)
        if bool(r["Z"]):
            fixed_dofs.add(2 * idx + 1)
    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

    u = np.zeros(ndof, dtype=float)
    I2 = np.eye(2)

    u1_arr = elems_df["Узел 1"].to_numpy(dtype=int)
    u2_arr = elems_df["Узел 2"].to_numpy(dtype=int)
    L0_arr = elems_df["L0, м"].to_numpy(dtype=float)

    converged_steps = 0
    last_res_norm = 0.0

    for step in range(1, n_load_steps + 1):
        lam = step / n_load_steps
        F_ext = lam * F_total

        for _ in range(max_iter):
            coords_cur = X0 + u.reshape((n_nodes, 2))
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
                d1 = slice(2 * i1, 2 * i1 + 2)
                d2 = slice(2 * i2, 2 * i2 + 2)
                F_int[d1] -= f_el
                F_int[d2] += f_el

                nn = np.outer(n_vec, n_vec)
                k_mat = (ea_eff / L0) * nn
                k_geom = (N_kn / l_cur) * (I2 - nn) if N_kn > 0.0 else np.zeros((2, 2))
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

    coords_def = X0 + u.reshape((n_nodes, 2))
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
            "X ср., м": round(0.5 * (X0[i1, 0] + X0[i2, 0]), 3),
            "L0, м": round(L0, 4),
            "L деф., м": round(l_cur, 4),
            "ε = (L - L0)/L0": round(eps, 6),
            "Нормальное усилие N, кН": round(N_kn, 3),
            "Напряжение σ = E·ε, МПа": round(sigma_mpa, 2) if not np.isnan(sigma_mpa) else None,
        })

    return u, coords_def, pd.DataFrame(rows), converged_steps, last_res_norm

rope_catalog = load_rope_catalog()

with st.sidebar:
    st.header("1. Геометрия нитей")
    len_left = st.number_input("Длина 1-й нити (левой), м:", 0.5, 200.0, 12.0, 0.5)
    len_right = st.number_input("Длина 2-й нити (правой), м:", 0.5, 200.0, 12.0, 0.5)
    angle_between = st.number_input("Угол между нитями в общем узле, град:", 20.0, 175.0, 90.0, 1.0)
    n_seg_left = st.number_input("Количество участков 1-й нити:", 1, 60, 12, 1)
    n_seg_right = st.number_input("Количество участков 2-й нити:", 1, 60, 12, 1)
        st.header("2. Закрепление свободных концов (6 степеней свободы)")
    dof_names = ("X", "Y", "Z", "UX", "UY", "UZ")
    st.caption("Левый конец (нить 1):")
    l_cols = st.columns(3)
    left_dofs = {
        d: l_cols[i % 3].checkbox(d, value=(d in ("X", "Y", "Z")), key=f"sup_l_{d}")
        for i, d in enumerate(dof_names)
    }
    st.caption("Правый конец (нить 2):")
    r_cols = st.columns(3)
    right_dofs = {
        d: r_cols[i % 3].checkbox(d, value=(d in ("X", "Y", "Z")), key=f"sup_r_{d}")
        for i, d in enumerate(dof_names)
    }

    st.header("3. Жёсткость нити")
    stiff_mode = st.radio(
        "Способ задания жёсткости:",
        ["По сортаменту канатов / профилей", "Как в ЛИРА-САПР (EF, q)"],
        index=0,
    )

    if stiff_mode == "По сортаменту канатов / профилей":
        sel_rope = st.selectbox("Канат / профиль из сортамента:", list(rope_catalog.keys()), index=0)
        A_def, E_def, q_def = rope_catalog[sel_rope]
        A_cm2 = st.number_input("Площадь сечения A, см²:", 0.05, 500.0, float(A_def), 0.1)
        E_mpa = st.number_input("Модуль упругости E, МПа:", 1000.0, 300000.0, float(E_def), 1000.0)
        EA_kn = (E_mpa * 1e3) * (A_cm2 * 1e-4)
        q_default_sw = float(q_def)
        A_cm2_for_sigma = A_cm2
        st.caption(f"Расчётная жёсткость: EF = {EA_kn:.2f} кН")
    else:
        EA_kn = st.number_input("Продольная жёсткость EF, кН:", 1e-6, 1e9, 20000.0, 100.0, format="%.4f")
        q_default_sw = 0.0200
        A_cm2_for_sigma = None

    tension_only = st.checkbox("Нить работает только на растяжение (N ≥ 0)", value=True)

    st.header("4. Нагрузки")
    use_conc = st.checkbox("Сосредоточенная нагрузка в общем узле", value=True)
    if use_conc:
        P_mid_z = st.number_input("Сила вниз Pz в общем узле, кН:", -2000.0, 2000.0, 10.0, 1.0)
        P_mid_x = st.number_input("Сила по горизонтали Px в общем узле, кН:", -2000.0, 2000.0, 0.0, 1.0)
    else:
        P_mid_z = 0.0
        P_mid_x = 0.0

    use_dist = st.checkbox("Распределённая нагрузка на стержни", value=True)
    if use_dist:
        q_left = st.number_input("Нагрузка на 1-ю нить q1, кН/м:", 0.0, 500.0, 2.0, 0.5)
        q_right = st.number_input("Нагрузка на 2-ю нить q2, кН/м:", 0.0, 500.0, 2.0, 0.5)
        proj_horiz = st.checkbox("Нагрузка на горизонтальную проекцию", value=True)
    else:
        q_left = 0.0
        q_right = 0.0
        proj_horiz = True

    use_sw = st.checkbox("Учитывать собственный вес нити", value=True)
    q_self_input = st.number_input(
        "Собственный вес q_св (вдоль оси), кН/м:",
        0.0,
        100.0,
        q_default_sw,
        0.001,
        format="%.5f",
    )
    q_self = q_self_input if use_sw else 0.0

    n_steps = st.slider("Число шагов нагружения:", 5, 60, 20)

nodes_df, elems_df, mid_id = build_two_cables_2d_mesh(
    len_left,
    len_right,
    angle_between,
    int(n_seg_left),
    int(n_seg_right),
    left_dofs,
    right_dofs,
)
F_total = build_nodal_loads_2d(
    nodes_df,
    elems_df,
    q_left,
    q_right,
    q_self,
    P_mid_x,
    P_mid_z,
    mid_id,
    proj_horiz,
)

U_vec, coords_def, elem_res, n_done, res_norm = solve_geom_nonlinear_2d(
    nodes_df,
    elems_df,
    F_total,
    EA_kn=EA_kn,
    A_cm2_for_sigma=A_cm2_for_sigma,
    tension_only=tension_only,
    n_load_steps=n_steps,
)

disp_2d = U_vec.reshape((-1, 2))
uz_mm = disp_2d[:, 1] * 1000.0
ux_mm = disp_2d[:, 0] * 1000.0
X0 = nodes_df[["X, м", "Z, м"]].to_numpy(dtype=float)

n_max_left = elem_res.loc[elem_res["Нить"] == "Нить 1 (левая)", "Нормальное усилие N, кН"].max()
n_max_right = elem_res.loc[elem_res["Нить"] == "Нить 2 (правая)", "Нормальное усилие N, кН"].max()
max_deflect_mm = float(np.min(uz_mm))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Макс. N (нить 1)", f"{n_max_left:.2f} кН")
m2.metric("Макс. N (нить 2)", f"{n_max_right:.2f} кН")
m3.metric("Макс. прогиб uz", f"{max_deflect_mm:.1f} мм")
m4.metric("Смещение общего узла (ux / uz)", f"{ux_mm[mid_id]:.1f} / {uz_mm[mid_id]:.1f} мм")

fig_geom = go.Figure()
fig_geom.add_trace(go.Scatter(
    x=X0[:, 0],
    y=X0[:, 1],
    mode="lines+markers",
    name="Исходная геометрия",
    line=dict(color="lightgray", width=2, dash="dash"),
    marker=dict(size=4, color="gray"),
))
fig_geom.add_trace(go.Scatter(
    x=coords_def[:, 0],
    y=coords_def[:, 1],
    mode="lines+markers",
    name="Деформированная геометрия",
    line=dict(color="royalblue", width=3.5),
    marker=dict(size=5, color="darkblue"),
))
sup_idx = [0, len(nodes_df) - 1]
fig_geom.add_trace(go.Scatter(
    x=X0[sup_idx, 0],
    y=X0[sup_idx, 1],
    mode="markers",
    name="Концы нитей",
    marker=dict(symbol="triangle-up", size=14, color="crimson"),
))
fig_geom.update_layout(
    title="2D-схема деформирования нитей (X–Z)",
    xaxis=dict(title="X, м", showgrid=True),
    yaxis=dict(title="Z, м", showgrid=True, scaleanchor="x", scaleratio=1),
    height=380,
    plot_bgcolor="white",
    margin=dict(l=20, r=20, t=40, b=20),
)
st.plotly_chart(fig_geom, use_container_width=True)

col_n, col_w = st.columns(2)

with col_n:
    fig_n = go.Figure()
    for _, er in elem_res.iterrows():
        i1 = int(er["Узел 1"])
        i2 = int(er["Узел 2"])
        n_val = float(er["Нормальное усилие N, кН"])
        x1, x2 = float(X0[i1, 0]), float(X0[i2, 0])
        fig_n.add_trace(go.Scatter(
            x=[x1, x1, x2, x2],
            y=[0.0, n_val, n_val, 0.0],
            fill="toself",
            fillcolor="rgba(46, 139, 87, 0.28)",
            line=dict(color="seagreen", width=2),
            hovertext=f"Эл. {int(er['Элемент'])} ({er['Нить']}): N = {n_val:.2f} кН",
            hoverinfo="text",
            showlegend=False,
        ))
    fig_n.update_layout(
        title="Эпюра нормальных усилий N, кН",
        xaxis=dict(title="X, м", showgrid=True),
        yaxis=dict(title="N, кН", showgrid=True, zeroline=True),
        height=340,
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_n, use_container_width=True)

with col_w:
    fig_w = go.Figure()
    fig_w.add_trace(go.Scatter(
        x=X0[:, 0],
        y=uz_mm,
        mode="lines+markers",
        fill="tozeroy",
        fillcolor="rgba(65, 105, 225, 0.25)",
        line=dict(color="royalblue", width=2.5),
        marker=dict(size=5, color="darkblue"),
        name="Прогиб uz, мм",
    ))
    fig_w.update_layout(
        title="Эпюра прогибов uz, мм",
        xaxis=dict(title="X, м", showgrid=True),
        yaxis=dict(title="uz, мм", showgrid=True, zeroline=True),
        height=340,
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_w, use_container_width=True)

left_flags = ", ".join(d for d in dof_names if left_dofs[d]) or "нет"
right_flags = ", ".join(d for d in dof_names if right_dofs[d]) or "нет"
st.caption(
    f"Связи — левый конец: [{left_flags}], правый конец: [{right_flags}]. "
    f"EF = {EA_kn:.2f} кН, шагов: {n_done}/{n_steps}, невязка: {res_norm:.2e} кН. "
    "Материал физически линейный (σ = E·ε)."
)

node_table = pd.DataFrame({
    "Узел": nodes_df["Узел"].astype(int),
    "X0, м": nodes_df["X, м"].round(3),
    "Z0, м": nodes_df["Z, м"].round(3),
    "ux, мм": ux_mm.round(2),
    "uz, мм": uz_mm.round(2),
    "X деф., м": coords_def[:, 0].round(4),
    "Z деф., м": coords_def[:, 1].round(4),
    "Связи": [
        ", ".join(d for d in dof_names if bool(r[d])) or "—"
        for _, r in nodes_df.iterrows()
    ],
})

t1, t2 = st.tabs(["Нормальные усилия и напряжения", "Перемещения узлов и связи"])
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
    file_name="two_cables_2d_lira_epures.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)


