import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Геометрически нелинейный расчёт 2 нитей", layout="wide")
st.title("Геометрически нелинейный расчёт двух нитей (физически линейный материал)")


def build_two_cables_mesh(
    span_left_m: float,
    span_right_m: float,
    sag_m: float,
    z_left_m: float,
    z_right_m: float,
    n_seg_left: int,
    n_seg_right: int,
    slack_ratio: float = 1.0,
):
    """Формирует узлы и элементы двух нитей, сходящихся в общем нижнем узле."""
    nodes = []
    elems = []

    x_mid = span_left_m
    z_mid = min(z_left_m, z_right_m) - sag_m

    for i in range(n_seg_left + 1):
        t = i / n_seg_left
        nodes.append({
            "Узел": i,
            "X, м": t * x_mid,
            "Z, м": z_left_m + t * (z_mid - z_left_m),
            "Опора X": (i == 0),
            "Опора Z": (i == 0),
        })

    for j in range(1, n_seg_right + 1):
        t = j / n_seg_right
        nid = n_seg_left + j
        is_right_sup = j == n_seg_right
        nodes.append({
            "Узел": nid,
            "X, м": x_mid + t * span_right_m,
            "Z, м": z_mid + t * (z_right_m - z_mid),
            "Опора X": is_right_sup,
            "Опора Z": is_right_sup,
        })

    coords = np.array([[n["X, м"], n["Z, м"]] for n in nodes], dtype=float)

    el_id = 1
    for i in range(n_seg_left):
        L_geom = float(np.linalg.norm(coords[i + 1] - coords[i]))
        elems.append({
            "Элемент": el_id,
            "Нить": "Левая нить",
            "Узел 1": i,
            "Узел 2": i + 1,
            "L0, м": L_geom * slack_ratio,
        })
        el_id += 1

    for j in range(n_seg_right):
        u1 = n_seg_left + j
        u2 = u1 + 1
        L_geom = float(np.linalg.norm(coords[u2] - coords[u1]))
        elems.append({
            "Элемент": el_id,
            "Нить": "Правая нить",
            "Узел 1": u1,
            "Узел 2": u2,
            "L0, м": L_geom * slack_ratio,
        })
        el_id += 1

    return pd.DataFrame(nodes), pd.DataFrame(elems), n_seg_left


def build_nodal_loads(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    q_left_kn_m: float,
    q_right_kn_m: float,
    P_mid_z_kn: float,
    mid_node_id: int,
    proj_horizontal: bool = True,
):
    """Собирает узловые нагрузки (кН) по X и Z для обеих нитей."""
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

    F[2 * mid_node_id + 1] -= P_mid_z_kn
    return F


def solve_geom_nonlinear_cables(
    nodes_df: pd.DataFrame,
    elems_df: pd.DataFrame,
    F_total: np.ndarray,
    E_mpa: float,
    A_cm2: float,
    tension_only: bool = True,
    n_load_steps: int = 20,
    max_iter: int = 80,
    tol: float = 1e-7,
):
    """Геометрически нелинейный расчёт методом Ньютона — Рафсона при E = const."""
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

    EA_kn = (E_mpa * 1e3) * (A_cm2 * 1e-4)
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
        sigma_mpa = (N_kn * 10.0) / A_cm2
        rows.append({
            "Элемент": int(er["Элемент"]),
            "Нить": er["Нить"],
            "Узел 1": i1,
            "Узел 2": i2,
            "L0, м": round(L0, 4),
            "L деф., м": round(l_cur, 4),
            "ε = (L - L0)/L0": round(eps, 6),
            "Усилие N, кН": round(N_kn, 3),
            "Напряжение σ = E·ε, МПа": round(sigma_mpa, 2),
        })

    return u, coords_def, pd.DataFrame(rows), converged_steps, last_res_norm


with st.sidebar:
    st.header("1. Геометрия двух нитей")
    span_left = st.number_input("Пролёт левой нити (по X), м:", 1.0, 200.0, 12.0, 0.5)
    span_right = st.number_input("Пролёт правой нити (по X), м:", 1.0, 200.0, 18.0, 0.5)
    z_left = st.number_input("Отметка левой опоры Z, м:", -50.0, 100.0, 6.0, 0.5)
    z_right = st.number_input("Отметка правой опоры Z, м:", -50.0, 100.0, 6.0, 0.5)
    sag_m = st.number_input("Стрела провеса общего узла вниз, м:", 0.05, 50.0, 4.0, 0.1)
    n_seg_left = st.slider("Число участков левой нити:", 2, 40, 14)
    n_seg_right = st.slider("Число участков правой нити:", 2, 40, 18)
    slack_ratio = st.number_input("Коэф. начальной длины L0 / L_геом:", 0.950, 1.050, 1.000, 0.001, format="%.3f")

    st.header("2. Линейно-упругий материал (E = const)")
    E_mpa = st.number_input("Модуль упругости E, МПа:", 1000.0, 300000.0, 160000.0, 1000.0)
    A_cm2 = st.number_input("Площадь сечения одной нити A, см²:", 0.1, 500.0, 5.0, 0.5)
    tension_only = st.checkbox("Нити работают только на растяжение (N ≥ 0)", value=True)

    st.header("3. Нагрузки и шаги расчёта")
    q_left = st.number_input("Нагрузка на левую нить q1, кН/м:", 0.0, 500.0, 5.0, 0.5)
    q_right = st.number_input("Нагрузка на правую нить q2, кН/м:", 0.0, 500.0, 5.0, 0.5)
    proj_horiz = st.checkbox("Нагрузка задана на горизонтальную проекцию", value=True)
    P_mid = st.number_input("Сосредоточенная сила в общем нижнем узле Pz, кН:", 0.0, 2000.0, 0.0, 1.0)
    n_steps = st.slider("Число шагов нагружения:", 5, 60, 20)

nodes_df, elems_df, mid_node_id = build_two_cables_mesh(
    span_left, span_right, sag_m, z_left, z_right, n_seg_left, n_seg_right, slack_ratio
)
F_total = build_nodal_loads(nodes_df, elems_df, q_left, q_right, P_mid, mid_node_id, proj_horiz)
U_vec, coords_def, elem_res, n_done, res_norm = solve_geom_nonlinear_cables(
    nodes_df, elems_df, F_total, E_mpa, A_cm2, tension_only=tension_only, n_load_steps=n_steps
)

disp_2d = U_vec.reshape((-1, 2))
ux_mid_mm = disp_2d[mid_node_id, 0] * 1000.0
uz_mid_mm = disp_2d[mid_node_id, 1] * 1000.0
n_max_left = elem_res.loc[elem_res["Нить"] == "Левая нить", "Усилие N, кН"].max()
n_max_right = elem_res.loc[elem_res["Нить"] == "Правая нить", "Усилие N, кН"].max()
sig_max = elem_res["Напряжение σ = E·ε, МПа"].max()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Макс. N (левая нить)", f"{n_max_left:.2f} кН")
m2.metric("Макс. N (правая нить)", f"{n_max_right:.2f} кН")
m3.metric("Макс. напряжение σ", f"{sig_max:.1f} МПа")
m4.metric("Смещение общего узла (ux / uz)", f"{ux_mid_mm:.1f} / {uz_mid_mm:.1f} мм")

fig = go.Figure()
X0 = nodes_df[["X, м", "Z, м"]].to_numpy(dtype=float)
fig.add_trace(go.Scatter(
    x=X0[:, 0],
    y=X0[:, 1],
    mode="lines+markers",
    name="Исходная геометрия",
    line=dict(color="lightgray", width=2, dash="dash"),
    marker=dict(size=4, color="gray"),
))
fig.add_trace(go.Scatter(
    x=coords_def[:, 0],
    y=coords_def[:, 1],
    mode="lines+markers",
    name="Деформированная геометрия",
    line=dict(color="royalblue", width=3),
      marker=dict(size=6, color="darkblue"),
))
sup_idx = nodes_df.index[nodes_df["Опора Z"]].tolist()
fig.add_trace(go.Scatter(
    x=X0[sup_idx, 0],
    y=X0[sup_idx, 1],
    mode="markers",
    name="Опоры",
    marker=dict(symbol="triangle-up", size=14, color="crimson"),
))
fig.update_layout(
    xaxis=dict(title="X, м", showgrid=True),
    yaxis=dict(title="Z, м", showgrid=True, scaleanchor="x", scaleratio=1),
    height=430,
    plot_bgcolor="white",
    margin=dict(l=20, r=20, t=20, b=20),
)
st.plotly_chart(fig, use_container_width=True)
st.caption(
    f"Выполнено шагов: {n_done}/{n_steps}, норма невязки: {res_norm:.2e} кН. "
    "Закон материала: σ = E·ε (физически линейный)."
)

node_table = pd.DataFrame({
    "Узел": nodes_df["Узел"].astype(int),
    "X0, м": nodes_df["X, м"].round(3),
    "Z0, м": nodes_df["Z, м"].round(3),
    "ux, мм": (disp_2d[:, 0] * 1000.0).round(2),
    "uz, мм": (disp_2d[:, 1] * 1000.0).round(2),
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
    file_name="two_cables_geom_nonlinear.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

