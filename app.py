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
sup_idx = [0, len(nodes_df) - 1]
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
    f"Угол между нитями: {angle_between:.1f}°, EF = {EA_kn:.2f} кН. "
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
sup_idx = [0, len(nodes_df) - 1]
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
    f"Угол между нитями: {angle_between:.1f}°, EF = {EA_kn:.2f} кН. "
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
sup_idx = [0, len(nodes_df) - 1]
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
    f"Угол между нитями: {angle_between:.1f}°, EF = {EA_kn:.2f} кН. "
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

