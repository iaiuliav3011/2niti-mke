iimport io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Геометрически нелинейный расчёт 2 нитей (2D)", layout="wide")
st.title("Геометрически нелинейный расчёт двух нитей в 2D (X–Z)")


def build_two_cables_2d_mesh(
    len_left_m: float,
    len_right_m: float,
    angle_between_deg: float,
    z_mid_m: float,
    n_seg_left: int,
    n_seg_right: int,
    slack_ratio: float = 1.0,
    left_fix_x: bool = True,
    left_fix_z: bool = True,
    right_fix_x: bool = True,
    right_fix_z: bool = True,
    mid_fix_x: bool = False,
    mid_fix_z: bool = False,
):
    """Формирует плоскую 2D-схему (X–Z) двух нитей с настраиваемыми опорами."""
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
            "Z, м": z_mid_m + s * cos_a,
            "Опора X": left_fix_x if is_sup else False,
            "Опора Z": left_fix_z if is_sup else False,
        })

    mid_id = len(nodes)
    nodes.append({
        "Узел": mid_id,
        "X, м": 0.0,
        "Z, м": float(z_mid_m),
        "Опора X": mid_fix_x,
        "Опора Z": mid_fix_z,
    })

    for j in range(1, n_seg_right + 1):
        s = (j / n_seg_right) * len_right_m
        is_sup = j == n_seg_right
        nodes.append({
            "Узел": len(nodes),
            "X, м": s * sin_a,
            "Z, м": z_mid_m + s * cos_a,
            "Опора X": right_fix_x if is_sup else False,
            "Опора Z": right_fix_z if is_sup else False,
        })

    coords = np.array([[n["X, м"], n["Z, м"]] for n in nodes], dtype=float)
    elems = []
    for idx in range(len(nodes) - 1):
        L_geom = float(np.linalg.norm(coords[idx + 1] - coords[idx]))
        cable_name = "Левая нить" if idx < mid_id else "Правая нить"
        elems.append({
            "Элемент": idx + 1,
            "Нить": cable_name,
            "Узел 1": idx,
            "Узел 2": idx + 1,
            "L0, м": L_geom * slack_ratio,
        })

    return pd.DataFrame(nodes), pd.DataFrame(elems), mid_id


def build_nodal_loads_2d(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    q_left_kn_m: float,
    q_right_kn_m: float,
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
        q_val = q_left_kn_m if er["Нить"] == "Левая нить" else q_right_kn_m
        if proj_horizontal:
            base_len = abs(coords[u2, 0] - coords[u1, 0])
        else:
            base_len = float(np.linalg.norm(coords[u2] - coords[u1]))
        fz_el = -q_val * base_len
        F[2 * u1 + 1] += 0.5 * fz_el
        F[2 * u2 + 1] += 0.5 * fz_el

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
        if bool(r["Опора X"]):
            fixed_dofs.add(2 * idx)
        if bool(r["Опора Z"]):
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
            "Усилие N, кН": round(N_kn, 3),
            "Напряжение σ = E·ε, МПа": round(sigma_mpa, 2) if not np.isnan(sigma_mpa) else None,
        })

    return u, coords_def, pd.DataFrame(rows), converged_steps, last_res_norm


with st.sidebar:
    st.header("1. 2D-геометрия двух нитей")
    angle_between = st.number_input("Угол между нитями в узле, град:", 20.0, 175.0, 90.0, 1.0)
    len_left = st.number_input("Длина левой нити, м:", 1.0, 200.0, 12.0, 0.5)
    len_right = st.number_input("Длина правой нити, м:", 1.0, 200.0, 12.0, 0.5)
    z_mid = st.number_input("Отметка общего нижнего узла Z, м:", -50.0, 100.0, 0.0, 0.5)
    n_seg_left = st.slider("Число участков левой нити:", 2, 40, 14)
    n_seg_right = st.slider("Число участков правой нити:", 2, 40, 14)
    slack_ratio = st.number_input("Коэф. начальной длины L0 / L_геом:", 0.950, 1.050, 1.000, 0.001, format="%.3f")

    st.header("2. Способ задания жёсткости нити")
    stiff_mode = st.radio(
        "Способ задания сечения:",
        ["Численное (как КЭ 310: EF, q)", "Сортамент (E и профиль / A)"],
        index=0,
    )

    if stiff_mode == "Численное (как КЭ 310: EF, q)":
        EA_kn = st.number_input("Продольная жёсткость EF, кН:", 1e-6, 1e9, 200.0, 10.0, format="%.4f")
        q_self = st.number_input("Собственный вес нити q (вдоль длины), кН/м:", 0.0, 100.0, 1e-6, 1e-6, format="%.6g")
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

    st.header("3. Опоры (связи X и Z)")
    sup_preset = {
        "Шарнирно-неподвижная (X и Z)": (True, True),
        "Подвижная по X (только Z)": (False, True),
        "Подвижная по Z (только X)": (True, False),
        "Свободный узел (без связей)": (False, False),
    }
    sup_keys = list(sup_preset.keys())
    left_sup_lbl = st.selectbox("Левая опора:", sup_keys, index=0)
    right_sup_lbl = st.selectbox("Правая опора:", sup_keys, index=0)
    mid_sup_lbl = st.selectbox("Общий нижний узел:", sup_keys, index=3)
    left_fix_x, left_fix_z = sup_preset[left_sup_lbl]
    right_fix_x, right_fix_z = sup_preset[right_sup_lbl]
    mid_fix_x, mid_fix_z = sup_preset[mid_sup_lbl]

    st.header("4. Вариант нагрузки и шаги расчёта")
    load_mode = st.radio(
        "Вариант нагрузки:",
        [
            "Распределённая + собственный вес",
            "Только распределённая",
            "Только собственный вес",
        ],
        index=0,
    )
    use_dist = load_mode in ("Распределённая + собственный вес", "Только распределённая")
    use_self = load_mode in ("Распределённая + собственный вес", "Только собственный вес")

    if use_dist:
        q_left = st.number_input("Нагрузка на левую нить q1, кН/м:", 0.0, 500.0, 5.0, 0.5)
        q_right = st.number_input("Нагрузка на правую нить q2, кН/м:", 0.0, 500.0, 5.0, 0.5)
        proj_horiz = st.checkbox("Нагрузка задана на горизонтальную проекцию", value=True)
    else:
        q_left = 0.0
        q_right = 0.0
        proj_horiz = True

    P_mid = st.number_input("Сосредоточенная сила в нижнем узле Pz, кН:", 0.0, 2000.0, 0.0, 1.0)
    n_steps = st.slider("Число шагов нагружения:", 5, 60, 20)

nodes_df, elems_df, mid_id = build_two_cables_2d_mesh(
    len_left,
    len_right,
    angle_between,
    z_mid,
    n_seg_left,
    n_seg_right,
    slack_ratio,
    left_fix_x=left_fix_x,
    left_fix_z=left_fix_z,
    right_fix_x=right_fix_x,
    right_fix_z=right_fix_z,
    mid_fix_x=mid_fix_x,
    mid_fix_z=mid_fix_z,
)
F_ext_user = build_nodal_loads_2d(nodes_df, elems_df, q_left, q_right, P_mid, mid_id, proj_horiz)
F_self = (
    build_nodal_loads_2d(nodes_df, elems_df, q_self, q_self, 0.0, mid_id, proj_horizontal=False)
    if use_self
    else np.zeros_like(F_ext_user)
)
F_total = F_ext_user + F_self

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

n_max_left = elem_res.loc[elem_res["Нить"] == "Левая нить", "Усилие N, кН"].max()
n_max_right = elem_res.loc[elem_res["Нить"] == "Правая нить", "Усилие N, кН"].max()
max_deflect_mm = float(np.min(uz_mm))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Макс. N (левая нить)", f"{n_max_left:.2f} кН")
m2.metric("Макс. N (правая нить)", f"{n_max_right:.2f} кН")
m3.metric("Макс. прогиб uz", f"{max_deflect_mm:.1f} мм")
m4.metric("Смещение нижнего узла (ux / uz)", f"{ux_mm[mid_id]:.1f} / {uz_mm[mid_id]:.1f} мм")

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
sup_idx = nodes_df.index[nodes_df["Опора X"] | nodes_df["Опора Z"]].tolist()
fig_geom.add_trace(go.Scatter(
    x=X0[sup_idx, 0],
    y=X0[sup_idx, 1],
    mode="markers",
    name="Опоры",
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
        n_val = float(er["Усилие N, кН"])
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
        title="Эпюра продольных усилий N, кН",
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
        title="Эпюра вертикальных прогибов uz, мм",
        xaxis=dict(title="X, м", showgrid=True),
        yaxis=dict(title="uz, мм", showgrid=True, zeroline=True),
        height=340,
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_w, use_container_width=True)

st.caption(
    f"Угол между нитями: {angle_between:.1f}°, EF = {EA_kn:.2f} кН, режим нагрузки: {load_mode}. "
    f"Выполнено шагов: {n_done}/{n_steps}, норма невязки: {res_norm:.2e} кН. "
    "Закон материала: σ = E·ε (физически линейный)."
)

node_table = pd.DataFrame({
    "Узел": nodes_df["Узел"].astype(int),
    "X0, м": nodes_df["X, м"].round(3),
    "Z0, м": nodes_df["Z, м"].round(3),
    "ux, мм": ux_mm.round(2),
    "uz, мм": uz_mm.round(2),
    "X деф., м": coords_def[:, 0].round(4),
    "Z деф., м": coords_def[:, 1].round(4),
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
    file_name="two_cables_2d_epures.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)


