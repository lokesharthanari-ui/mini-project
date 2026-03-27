import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─────────────────────────────────────────────────────────────────────────────
# COLOR PALETTE  (matches the reference video)
# ─────────────────────────────────────────────────────────────────────────────
BG_COLOR    = "#0E1117"
CARD_BG     = "#12151E"
NEON_GREEN  = "#00FF88"
NEON_PURPLE = "#7B2FFF"
NEON_BLUE   = "#00C8FF"
NEON_ORANGE = "#FF8C42"
NEON_RED    = "#FF4444"
NEON_CYAN   = "#00FFFF"
GRID_COLOR  = "rgba(255,255,255,0.05)"
TEXT_COLOR  = "#E0E0FF"


def _dark_layout(title="", xtitle="", ytitle="", height=380):
    return dict(
        title=dict(text=title, font=dict(color=NEON_GREEN, size=14, family="Inter"), x=0.01),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor="#0A0D14",
        font=dict(color=TEXT_COLOR, family="Inter", size=11),
        height=height,
        xaxis=dict(
            title=dict(text=xtitle, font=dict(color=NEON_BLUE, size=11)),
            gridcolor=GRID_COLOR,
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#6677AA"),
            showspikes=True, spikecolor=NEON_GREEN, spikethickness=1,
        ),
        yaxis=dict(
            title=dict(text=ytitle, font=dict(color=NEON_BLUE, size=11)),
            gridcolor=GRID_COLOR,
            zerolinecolor="rgba(255,255,255,0.1)",
            tickfont=dict(color="#6677AA"),
            showspikes=True, spikecolor=NEON_PURPLE, spikethickness=1,
        ),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1A1E2E", bordercolor=NEON_GREEN,
                        font=dict(color="white", size=12, family="Inter")),
        margin=dict(l=30, r=20, t=45, b=30),
        legend=dict(
            bgcolor="rgba(10,13,20,0.85)", bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1, font=dict(color=TEXT_COLOR, size=10),
            orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
        ),
    )


def calculate_trajectory(v, angle_deg, g, time_fraction=1.0):
    """Returns (x, y, t_flight). Handles angle=0 edge case."""
    if angle_deg <= 0:
        d = v * (2 * v * 0.001 / g) if g > 0 else 0
        return np.array([0.0, d * time_fraction]), np.array([0.0, 0.0]), 0.0
    angle_rad = np.radians(angle_deg)
    t_flight  = (2 * v * np.sin(angle_rad)) / g
    t         = np.linspace(0, t_flight * time_fraction, 400)
    x = v * np.cos(angle_rad) * t
    y = np.clip(v * np.sin(angle_rad) * t - 0.5 * g * t**2, 0, None)
    return x, y, t_flight


def plot_trajectory(v, angle_deg, g, time_fraction=1.0):
    """
    Premium trajectory chart matching the reference video:
    glowing neon-green path, gradient fill, orange ball with glow ring,
    ghost full path, apex marker, ground line, range annotation.
    """
    x, y, t_flight   = calculate_trajectory(v, angle_deg, g, time_fraction)
    xf, yf, _         = calculate_trajectory(v, angle_deg, g, 1.0)
    max_r = float(max(xf)) if len(xf) > 1 else 10.0
    max_h = float(max(yf)) if len(yf) > 1 else 10.0
    elapsed = t_flight * time_fraction

    fig = go.Figure()

    # Background radial glow (fake it with a filled ellipse scatter)
    glow_x = np.linspace(0, max_r, 100)
    glow_y = np.full(100, 0.0)
    fig.add_trace(go.Scatter(
        x=glow_x, y=glow_y, mode="lines",
        line=dict(color="rgba(0,255,136,0.0)"),
        fill="toself", fillcolor="rgba(0,255,136,0.03)",
        hoverinfo="skip", showlegend=False
    ))

    # Ghost full path
    fig.add_trace(go.Scatter(
        x=xf, y=yf, mode="lines",
        name="Full Path",
        line=dict(color="rgba(0,255,136,0.12)", width=2, dash="dot"),
        hoverinfo="skip"
    ))

    # Gradient fill under active path
    fig.add_trace(go.Scatter(
        x=np.concatenate([x, x[::-1]]),
        y=np.concatenate([y, np.zeros(len(y))]),
        fill="toself", fillcolor="rgba(0,255,136,0.07)",
        line=dict(color="rgba(0,0,0,0)"),
        hoverinfo="skip", showlegend=False
    ))

    # Outer glow (wide, faint)
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name="",
        line=dict(color="rgba(0,255,136,0.22)", width=12),
        hoverinfo="skip", showlegend=False
    ))
    # Mid glow
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name="",
        line=dict(color="rgba(0,255,136,0.40)", width=6),
        hoverinfo="skip", showlegend=False
    ))
    # Core bright line
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", name="Trajectory",
        line=dict(color=NEON_GREEN, width=2.5),
        hovertemplate="<b>Distance:</b> %{x:.2f} m<br><b>Height:</b> %{y:.2f} m<extra></extra>"
    ))

    # Launch marker
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers", name="Launch",
        marker=dict(color=NEON_GREEN, size=12, symbol="triangle-up",
                    line=dict(color="white", width=2)),
        hovertemplate="<b>Launch Point</b><extra></extra>"
    ))

    # Projectile ball with glow rings
    if len(x) > 0:
        cx, cy = float(x[-1]), float(y[-1])
        for sz, alpha in [(32, 0.12), (22, 0.22), (14, 1.0)]:
            clr = f"rgba(255,140,66,{alpha})" if alpha < 1 else NEON_ORANGE
            fig.add_trace(go.Scatter(
                x=[cx], y=[cy], mode="markers",
                name="Projectile" if alpha == 1.0 else "",
                marker=dict(color=clr, size=sz,
                            line=dict(color="white" if alpha == 1.0 else "rgba(0,0,0,0)",
                                      width=2 if alpha == 1.0 else 0)),
                hoverinfo="skip" if alpha < 1 else "all",
                showlegend=alpha == 1.0,
                hovertemplate=f"X: {cx:.1f} m | Y: {cy:.1f} m | T: {elapsed:.2f}s<extra></extra>"
            ))

    # Apex marker
    if angle_deg > 0:
        ar = np.radians(angle_deg)
        t_ap = (v * np.sin(ar)) / g
        xa = v * np.cos(ar) * t_ap
        ya = max_h
        if elapsed >= t_ap or time_fraction >= 1.0:
            fig.add_trace(go.Scatter(
                x=[xa], y=[ya], mode="markers+text", name="Apex",
                marker=dict(color=NEON_PURPLE, size=10, symbol="diamond",
                            line=dict(color="white", width=1.5)),
                text=[f"  ▲ {ya:.1f}m"], textposition="middle right",
                textfont=dict(color=NEON_PURPLE, size=10),
                hovertemplate=f"<b>Apex</b>: {ya:.1f} m<extra></extra>"
            ))

    # Ground line
    fig.add_shape(type="line", x0=0, x1=max_r * 1.1, y0=0, y1=0,
                  line=dict(color="rgba(255,255,255,0.15)", width=1.5, dash="dot"))

    # Range annotation at landing
    if time_fraction >= 1.0:
        fig.add_annotation(
            x=max_r, y=0, text=f"  🏁 {max_r:.1f} m",
            showarrow=False, font=dict(color=NEON_GREEN, size=11), xanchor="left"
        )

    layout = _dark_layout(
        title=f"🚀 Trajectory  |  θ={angle_deg}°  v={v} m/s  g={g} m/s²  t={elapsed:.2f}s",
        xtitle="Horizontal Distance (m)",
        ytitle="Vertical Height (m)",
        height=370
    )
    layout["xaxis"]["range"] = [0, max(max_r * 1.12, 10)]
    layout["yaxis"]["range"] = [0, max(max_h * 1.40, 10)]
    fig.update_layout(**layout)
    return fig


def plot_angle_vs_range(v, g, current_angle=45.0):
    """Neon purple curve + vertical guides + star at 45° + orange dot at current angle."""
    angles = np.arange(0, 91, 0.5)
    ranges = (v**2 * np.sin(np.radians(2 * angles))) / g
    opt_r  = float((v**2) / g)              # max at 45°
    cur_r  = float((v**2 * np.sin(np.radians(2 * current_angle))) / g)

    fig = go.Figure()

    # Fill
    fig.add_trace(go.Scatter(
        x=np.concatenate([angles, angles[::-1]]),
        y=np.concatenate([ranges, np.zeros(len(ranges))]),
        fill="toself", fillcolor="rgba(123,47,255,0.07)",
        line=dict(color="rgba(0,0,0,0)"), hoverinfo="skip", showlegend=False
    ))
    # Outer glow
    fig.add_trace(go.Scatter(
        x=angles, y=ranges, mode="lines", name="",
        line=dict(color="rgba(123,47,255,0.28)", width=8),
        hoverinfo="skip", showlegend=False
    ))
    # Core curve
    fig.add_trace(go.Scatter(
        x=angles, y=ranges, mode="lines", name="Range Curve",
        line=dict(color=NEON_PURPLE, width=2.5),
        hovertemplate="θ=%{x}° → %{y:.1f} m<extra></extra>"
    ))
    # Vertical guides
    for ax, ry, clr, lbl in [(45, opt_r, NEON_RED, "45° Optimal"),
                               (current_angle, cur_r, NEON_ORANGE, f"{current_angle}° Selected")]:
        fig.add_shape(type="line", x0=ax, x1=ax, y0=0, y1=ry,
                      line=dict(color=clr.replace(")", ",0.45)").replace("rgb", "rgba"), width=1.5, dash="dash"))
    # Optimal star
    fig.add_trace(go.Scatter(
        x=[45], y=[opt_r], mode="markers+text", name="Optimal (45°)",
        marker=dict(color=NEON_RED, size=14, symbol="star",
                    line=dict(color="white", width=1.5)),
        text=["  45° Max"], textposition="middle right",
        textfont=dict(color=NEON_RED, size=11),
        hovertemplate=f"<b>45° Max</b>: {opt_r:.1f} m<extra></extra>"
    ))
    # Current angle dot
    fig.add_trace(go.Scatter(
        x=[current_angle], y=[cur_r], mode="markers+text",
        name=f"Your Angle ({current_angle}°)",
        marker=dict(color=NEON_ORANGE, size=12, symbol="circle",
                    line=dict(color="white", width=2)),
        text=[f"  {current_angle}°"], textposition="middle right",
        textfont=dict(color=NEON_ORANGE, size=11),
        hovertemplate=f"θ={current_angle}° → {cur_r:.1f} m<extra></extra>"
    ))

    fig.update_layout(**_dark_layout(
        title="📐 Launch Angle vs Horizontal Range",
        xtitle="Launch Angle (°)",
        ytitle="Range (m)",
        height=300
    ))
    return fig


def plot_accuracy_gauge(r2_pct, model_name, color=None):
    """
    Circular gauge — matches the reference video's accuracy % ring.
    """
    if color is None:
        color = NEON_GREEN if r2_pct >= 90 else NEON_ORANGE if r2_pct >= 70 else NEON_RED

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=r2_pct,
        number=dict(suffix="%", font=dict(color=color, size=26, family="Outfit")),
        title=dict(text=model_name, font=dict(color="#9999CC", size=11, family="Inter")),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#333355",
                      tickfont=dict(color="#555577", size=9)),
            bar=dict(color=color, thickness=0.28),
            bgcolor="rgba(18,21,30,0.9)",
            borderwidth=0,
            steps=[
                dict(range=[0, 50],  color="rgba(255,68,68,0.08)"),
                dict(range=[50, 80], color="rgba(255,140,66,0.08)"),
                dict(range=[80, 100],color="rgba(0,255,136,0.08)"),
            ],
            threshold=dict(
                line=dict(color=color, width=2),
                thickness=0.8, value=r2_pct
            )
        )
    ))
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(family="Inter", color=TEXT_COLOR),
        height=180,
        margin=dict(l=20, r=20, t=30, b=10)
    )
    return fig


def plot_model_bar(models_info, best_name):
    """Horizontal bars — R² comparison for all models."""
    names  = list(models_info.keys())
    r2s    = [models_info[m]["r2"] * 100 for m in names]
    colors = [NEON_GREEN if n == best_name else NEON_PURPLE for n in names]

    fig = go.Figure(go.Bar(
        y=names, x=r2s, orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.1)", width=1)),
        text=[f"{v:.1f}%" for v in r2s],
        textposition="outside",
        textfont=dict(color=TEXT_COLOR, size=11),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>"
    ))
    fig.update_layout(
        paper_bgcolor=BG_COLOR, plot_bgcolor="#0A0D14",
        font=dict(color=TEXT_COLOR, family="Inter"),
        xaxis=dict(range=[0, 110], gridcolor=GRID_COLOR, tickfont=dict(color="#6677AA")),
        yaxis=dict(gridcolor=GRID_COLOR, tickfont=dict(color="#BBBDDD")),
        height=190,
        margin=dict(l=10, r=50, t=10, b=10),
        showlegend=False
    )
    return fig
