import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Расчёт 2 нитей (сверка с ЛИРА-САПР, КЭ 310)", layout="wide")
st.title("Геометрически нелинейный расчёт двух нитей (сверка с ЛИРА-САПР)")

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


def build_two_cables_2d_mesh(
    len_left_m: float,
    len_right_m: float,
    angle_between_deg: float,
    n_seg_left: int,
    n_seg_right: int,
    left_dofs: dict,
    mid_dofs: dict,
    right_dofs: dict,
):
    """Формирует плоскую 2D-схему (X–Z) двух нитей со стыком в (0, 0)."""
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
        "X": bool(mid_dofs["X"]),
        "Y": bool(mid_dofs["Y"]),
        "Z": bool(mid_dofs["Z"]),
        "UX": bool(mid_dofs["UX"]),
        "UY": bool(mid_dofs["UY"]),
        "UZ": bool(mid_dofs["UZ"]),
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


def build_nodal_loads_lira(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    load_input_mode: str,
    p_node_kn: float,
    q_left_kn_m: float,
    q_right_kn_m: float,
    q_self_kn_m: float,
    P_mid_x_kn: float,
    P_mid_z_kn: float,
    mid_id: int,
):
    """Собирает узловой вектор нагрузок (кН) по X и Z точно по схеме ЛИРА-САПР."""
    n_nodes = len(nodes_df)
    F = np.zeros(2 * n_nodes, dtype=float)
    coords = nodes_df[["X, м", "Z, м"]].to_numpy(dtype=float)

    if load_input_mode == "Узловые силы Pz в каждом узле (как 0.001 кН в ЛИРА)":
        for idx in range(n_nodes):
            F[2 * idx + 1] -= p_node_kn
    else:
        for _, er in elems_df.iterrows():
            u1 = int(er["Узел 1"])
            u2 = int(er["Узел 2"])
            l_seg = float(np.linalg.norm(coords[u2] - coords[u1]))
            q_dist = q_left_kn_m if er["Нить"] == "Нить 1 (левая)" else q_right_kn_m
            fz_el = -q_dist * l_seg
            F[2 * u1 + 1] += 0.5 * fz_el
            F[2 * u2 + 1] += 0.5 * fz_el

    if q_self_kn_m > 0.0:
        for _, er in elems_df.iterrows():
            u1 = int(er["Узел 1"])
            u2 = int(er["Узел 2"])
            l_seg = float(np.linalg.norm(coords[u2] - coords[u1]))
            fz_sw = -q_self_kn_m * l_seg
            F[2 * u1 + 1] += 0.5 * fz_sw
            F[2 * u2 + 1] += 0.5 * fz_sw

    F[2 * mid_id] += P_mid_x_kn
    F[2 * mid_id + 1] -= P_mid_z_kn
    return F


def solve_lira_ke310(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    F_total: np.ndarray,
    EA_kn: float,
    A_cm2_for_sigma=None,
    tension_only: bool = True,
    n_load_steps: int = 30,
    max_iter: int = 120,
    tol: float = 1e-9,
):
    """
    Геометрически нелинейный расчёт нити КЭ 310 (Total Lagrangian, EF = const).
    Демпфирование шага Ньютона — Рафсона (line search) исключает выбросы мягкой нити.
    """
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

    def eval_internal(u_vec: np.ndarray, geom_floor: float):
        coords_cur = X0 + u_vec.reshape((n_nodes, 2))
        F_int = np.zeros(ndof, dtype=float)
        Kt = np.zeros((ndof, ndof), dtype=float)
        for idx in range(len(elems_df)):
            i1 = u1_arr[idx]
            i2 = u2_arr[idx]
            L0 = L0_arr[idx]
            dx = coords_cur[i2] - coords_cur[i1]
            l_cur = float(np.linalg.norm(dx))
            if l_cur < 1e-12:
                continue

            n_vec = dx / l_cur
            eps = (l_cur - L0) / L0
            N_kn = EA_kn * eps

            if tension_only and N_kn < 0.0:
                N_kn = 0.0
                ea_eff = EA_kn * 1e-8
            else:
                ea_eff = EA_kn

            f_el = N_kn * n_vec
            d1 = slice(2 * i1, 2 * i1 + 2)
            d2 = slice(2 * i2, 2 * i2 + 2)
            F_int[d1] -= f_el
            F_int[d2] += f_el

            nn = np.outer(n_vec, n_vec)
            k_mat = (ea_eff / L0) * nn
            n_geom = max(N_kn, geom_floor)
            k_geom = (n_geom / l_cur) * (I2 - nn)
            k_e = k_mat + k_geom

            Kt[d1, d1] += k_e
            Kt[d1, d2] -= k_e
            Kt[d2, d1] -= k_e
            Kt[d2, d2] += k_e
        return F_int, Kt

    converged_steps = 0
    last_res_norm = 0.0

    for step in range(1, n_load_steps + 1):
        lam = step / n_load_steps
        F_ext = lam * F_total
        ref_scale = max(1e-6, float(np.linalg.norm(F_ext[free_dofs])))

        for it in range(max_iter):
            geom_floor = 1e-4 if it < 3 else 0.0
            F_int, Kt = eval_internal(u, geom_floor=geom_floor)
            R_free = (F_ext - F_int)[free_dofs]
            res_norm = float(np.linalg.norm(R_free))
            last_res_norm = res_norm
            if res_norm <= tol * ref_scale:
                break

            Kt_ff = Kt[np.ix_(free_dofs, free_dofs)]
            try:
                du_free = np.linalg.solve(Kt_ff, R_free)
            except np.linalg.LinAlgError:
                du_free = np.linalg.solve(Kt_ff + 1e-6 * np.eye(len(free_dofs)), R_free)

            alpha = 1.0
            while alpha > 1e-3:
                u_try = u.copy()
                u_try[free_dofs] += alpha * du_free
                F_try, _ = eval_internal(u_try, geom_floor=0.0)
                if float(np.linalg.norm((F_ext - F_try)[free_dofs])) <= res_norm * 1.05:
                    u = u_try
                    break
                alpha *= 0.5
            else:
                u[free_dofs] += 0.1 * du_free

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
            "L0, м": round(L0, 5),
            "L деф., м": round(l_cur, 5),
            "ε = (L - L0)/L0": round(eps, 7),
            "Нормальное усилие N, кН": round(N_kn, 5),
            "Напряжение σ = E·ε, МПа": round(sigma_mpa, 2) if not np.isnan(sigma_mpa) else None,
        })

    return u, coords_def, pd.DataFrame(rows), converged_steps, last_res_norm


with st.sidebar:
    st.header("1. Геометрия нитей")
    len_left = st.number_input("Длина 1-й нити (левой), м:", 0.1, 200.0, 1.0, 0.1)
    len_right = st.number_input("Длина 2-й нити (правой), м:", 0.1, 200.0, 2.0, 0.1)
    angle_between = st.number_input("Угол между нитями в общем узле, град:", 20.0, 175.0, 90.0, 1.0)
    n_seg_left = st.number_input("Количество участков 1-й нити:", 1, 60, 10, 1)
    n_seg_right = st.number_input("Количество участков 2-й нити:", 1, 60, 20, 1)

    st.header("2. Связи (6 степеней свободы)")
    dof_names = ("X", "Y", "Z", "UX", "UY", "UZ")
    st.caption("Левый конец (нить 1):")
    l_cols = st.columns(3)
    left_dofs = {
        d: l_cols[i % 3].checkbox(d, value=(d in ("X", "Y", "Z")), key=f"sup_l_{d}")
        for i, d in enumerate(dof_names)
    }
    st.caption("Общий нижний стык:")
    m_cols = st.columns(3)
    mid_dofs = {
        d: m_cols[i % 3].checkbox(d, value=(d in ("X", "Y", "Z")), key=f"sup_m_{d}")
        for i, d in enumerate(dof_names)
    }
    st.caption("Правый конец (нить 2):")
    r_cols = st.columns(3)
    right_dofs = {
        d: r_cols[i % 3].checkbox(d, value=(d in ("X", "Y", "Z")), key=f"sup_r_{d}")
        for i, d in enumerate(dof_names)
    }

    st.header("3. Жёсткость КЭ 310")
    stiff_mode = st.radio(
        "Способ задания жёсткости:",
        ["Как в ЛИРА-САПР (EF, q)", "По сортаменту канатов"],
        index=0,
    )
    if stiff_mode == "Как в ЛИРА-САПР (EF, q)":
        EA_kn = st.number_input("Продольная жёсткость EF, кН:", 1e-6, 1e9, 200.0, 10.0, format="%.4f")
        q_default_sw = st.number_input(
            "Погонный вес q (как в КЭ 310), кН/м:",
            0.0,
            100.0,
            1e-6,
            1e-6,
            format="%.6g",
        )
        A_cm2_for_sigma = None
    else:
        sel_rope = st.selectbox("Канат из сортамента:", list(ROPE_SORTAMENT.keys()), index=0)
        A_def, E_def, q_def = ROPE_SORTAMENT[sel_rope]
        A_cm2 = st.number_input("Площадь сечения A, см²:", 0.05, 500.0, float(A_def), 0.1)
        E_mpa = st.number_input("Модуль упругости E, МПа:", 1000.0, 300000.0, float(E_def), 1000.0)
        EA_kn = (E_mpa * 1e3) * (A_cm2 * 1e-4)
        q_default_sw = float(q_def)
        A_cm2_for_sigma = A_cm2
        st.caption(f"Расчётная жёсткость: EF = {EA_kn:.2f} кН")

    tension_only = st.checkbox("Нить работает только на растяжение (N ≥ 0)", value=True)

    st.header("4. Нагрузки (как в ЛИРА-САПР)")
    load_input_mode = st.radio(
        "Тип нагрузки на ветви:",
        [
            "Узловые силы Pz в каждом узле (как 0.001 кН в ЛИРА)",
            "Погонная нагрузка q вдоль длины нити, кН/м",
        ],
        index=0,
    )
    if load_input_mode == "Узловые силы Pz в каждом узле (как 0.001 кН в ЛИРА)":
        p_node_kn = st.number_input("Узловая сила вниз Pz на узел, кН:", 0.0, 1000.0, 0.001, 0.001, format="%.6g")
        q_left = 0.0
        q_right = 0.0
    else:
        p_node_kn = 0.0
        q_left = st.number_input("Погонная нагрузка на 1-ю нить q1, кН/м:", 0.0, 500.0, 0.01, 0.005, format="%.5f")
        q_right = st.number_input("Погонная нагрузка на 2-ю нить q2, кН/м:", 0.0, 500.0, 0.01, 0.005, format="%.5f")

    use_sw = st.checkbox("Учитывать погонный вес q из КЭ 310", value=True)
    q_self = q_default_sw if use_sw else 0.0

    P_mid_z = st.number_input("Доп. сила вниз Pz в общем стыке, кН:", -2000.0, 2000.0, 0.0, 0.1, format="%.4f")
    P_mid_x = st.number_input("Доп. сила по X Px в общем стыке, кН:", -2000.0, 2000.0, 0.0, 0.1, format="%.4f")
    n_steps = st.slider("Число шагов нагружения:", 10, 80, 30)

nodes_df, elems_df, mid_id = build_two_cables_2d_mesh(
    len_left,
    len_right,
    angle_between,
    int(n_seg_left),
    int(n_seg_right),
    left_dofs,
    mid_dofs,
    right_dofs,
)
F_total = build_nodal_loads_lira(
    nodes_df,
    elems_df,
    load_input_mode,
    p_node_kn,
    q_left,
    q_right,
    q_self,
    P_mid_x,
    P_mid_z,
    mid_id,
)

U_vec, coords_def, elem_res, n_done, res_norm = solve_lira_ke310(
    nodes_df,
    elems_df,
    F_total,
    EA_kn=EA_kn,
    A_cm2_for_sigma=A_cm2_for_sigma,
    tension_only=tension_only,
    n_load_steps=n_steps,
)

disp_2d = U_vec.reshape((-1, 2))
ux_mm = disp_2d[:, 0] * 1000.0
uz_mm = disp_2d[:, 1] * 1000.0
X0 = nodes_df[["X, м", "Z, м"]].to_numpy(dtype=float)

n_max_left = elem_res.loc[elem_res["Нить"] == "Нить 1 (левая)", "Нормальное усилие N, кН"].max()
n_max_right = elem_res.loc[elem_res["Нить"] == "Нить 2 (правая)", "Нормальное усилие N, кН"].max()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Макс. N (нить 1)", f"{n_max_left:.4f} кН")
m2.metric("Макс. N (нить 2)", f"{n_max_right:.4f} кН")
m3.metric("Диапазон X(G) = ux, мм", f"{ux_mm.min():.3f} … {ux_mm.max():.3f}")
m4.metric("Диапазон Z(G) = uz, мм", f"{uz_mm.min():.3f} … {uz_mm.max():.3f}")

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
sup_idx = nodes_df.index[nodes_df["X"] | nodes_df["Z"]].tolist()
fig_geom.add_trace(go.Scatter(
    x=X0[sup_idx, 0],
    y=X0[sup_idx, 1],
    mode="markers",
    name="Опоры (X, Z)",
    marker=dict(symbol="triangle-up", size=14, color="crimson"),
))
fig_geom.update_layout(
    title="2D-схема деформирования нитей (X–Z)",
    xaxis=dict(title="X, м", showgrid=True),
    yaxis=dict(title="Z, м", showgrid=True, scaleanchor="x", scaleratio=1),
    height=360,
    plot_bgcolor="white",
    margin=dict(l=20, r=20, t=40, b=20),
)
st.plotly_chart(fig_geom, use_container_width=True)

col_n, col_ux, col_uz = st.columns(3)

with col_n:
    fig_n = go.Figure()
    xs_n = []
    ys_n = []
    for _, er in elem_res.iterrows():
        i1 = int(er["Узел 1"])
        i2 = int(er["Узел 2"])
        n_val = float(er["Нормальное усилие N, кН"])
        xs_n.extend([float(X0[i1, 0]), float(X0[i2, 0])])
        ys_n.extend([n_val, n_val])
    if xs_n:
        fig_n.add_trace(go.Scatter(
            x=[xs_n[0]] + xs_n + [xs_n[-1]],
            y=[0.0] + ys_n + [0.0],
            fill="toself",
            fillcolor="rgba(46, 139, 87, 0.28)",
            line=dict(color="seagreen", width=2.5),
            name="N, кН",
        ))
    fig_n.update_layout(
        title="Эпюра N, кН",
        xaxis=dict(title="X, м", showgrid=True),
        yaxis=dict(title="N, кН", showgrid=True, zeroline=True),
        height=320,
        plot_bgcolor="white",
        margin=dict(l=15, r=15, t=40, b=15),
    )
    st.plotly_chart(fig_n, use_container_width=True)

with col_ux:
    fig_ux = go.Figure()
    fig_ux.add_trace(go.Scatter(
        x=X0[:, 0],
        y=ux_mm,
        mode="lines+markers",
        fill="tozeroy",
        fillcolor="rgba(220, 20, 60, 0.20)",
        line=dict(color="crimson", width=2.5),
        marker=dict(size=4, color="darkred"),
        name="ux, мм",
    ))
    fig_ux.update_layout(
        title="Перемещения X(G) = ux, мм",
        xaxis=dict(title="X, м", showgrid=True),
        yaxis=dict(title="ux, мм", showgrid=True, zeroline=True),
        height=320,
        plot_bgcolor="white",
        margin=dict(l=15, r=15, t=40, b=15),
    )
    st.plotly_chart(fig_ux, use_container_width=True)

with col_uz:
    fig_uz = go.Figure()
    fig_uz.add_trace(go.Scatter(
        x=X0[:, 0],
        y=uz_mm,
        mode="lines+markers",
        fill="tozeroy",
        fillcolor="rgba(65, 105, 225, 0.25)",
        line=dict(color="royalblue", width=2.5),
        marker=dict(size=4, color="darkblue"),
        name="uz, мм",
    ))
    fig_uz.update_layout(
        title="Прогибы Z(G) = uz, мм",
        xaxis=dict(title="X, м", showgrid=True),
        yaxis=dict(title="uz, мм", showgrid=True, zeroline=True),
        height=320,
        plot_bgcolor="white",
        margin=dict(l=15, r=15, t=40, b=15),
    )
    st.plotly_chart(fig_uz, use_container_width=True)

st.caption(
    f"EF = {EA_kn:.4f} кН, q = {q_self:.6g} кН/м. "
    f"Шагов: {n_done}/{n_steps}, невязка равновесия: {res_norm:.2e} кН. "
    "Материал физически линейный (σ = E·ε)."
)

node_table = pd.DataFrame({
    "Узел": nodes_df["Узел"].astype(int),
    "X0, м": nodes_df["X, м"].round(4),
    "Z0, м": nodes_df["Z, м"].round(4),
    "ux = X(G), мм": ux_mm.round(4),
    "uz = Z(G), мм": uz_mm.round(4),
    "X деф., м": coords_def[:, 0].round(5),
    "Z деф., м": coords_def[:, 1].round(5),
    "Связи": [
        ", ".join(d for d in dof_names if bool(r[d])) or "—"
        for _, r in nodes_df.iterrows()
    ],
})

t1, t2 = st.tabs(["Нормальные усилия N", "Перемещения узлов X(G) и Z(G)"])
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
    file_name="two_cables_lira_ke310.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

