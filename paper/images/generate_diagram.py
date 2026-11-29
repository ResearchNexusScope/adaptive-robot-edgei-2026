#!/usr/bin/env python3
"""
Generate IEEE Publication-Quality System Architecture Diagram for:
"Adaptive Robot for Post Disaster Response and Survey using SLAM and Dynamic AI Model for Situational Navigation"
Architecture: Real Implementation with Non-YOLO Liquid Time-Constant (LTC) Networks, INT8 Quantization, and TinyML on Raspberry Pi.
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

def generate_svg() -> str:
    # Canvas dimensions
    width = 1600
    height = 920

    # 6 columns layout
    cols = 6
    margin_x = 40
    gap_x = 24
    col_w = int((width - 2 * margin_x - (cols - 1) * gap_x) / cols)  # ~230px
    top_y = 60
    top_h = 130
    arrow_y = top_y + top_h // 2

    # Column definitions
    columns_data = [
        {
            "header": "Input Layer",
            "sub": "Multi-Modal Sensory Array",
            "top_icon": "sensors",
            "color": "#1E3A8A", # Dark Blue
            "light_color": "#EFF6FF",
            "border_color": "#3B82F6",
            "boxes": [
                {
                    "title": "Hardware Sensors",
                    "lines": [
                        "• RPLidar A2 (360° 2D Laser)",
                        "• MPU6050 6-DoF IMU (Acc/Gyro)",
                        "• Ultrasonic Array (Front/L/R)",
                        "• Dual Quadrature Encoders"
                    ]
                },
                {
                    "title": "Interfaces & Bus",
                    "lines": [
                        "• USB 2.0 (LiDAR @ 10 Hz)",
                        "• I2C Bus @ 400 kHz (IMU @ 100 Hz)",
                        "• GPIO Pulse Capture (Encoders)",
                        "• Direct SBC integration"
                    ]
                },
                {
                    "title": "ROS 2 Humble Middleware",
                    "lines": [
                        "• /scan (LaserScan)",
                        "• /imu/data (Imu)",
                        "• /odom (Odometry)",
                        "• Zero cloud telemetry"
                    ]
                }
            ]
        },
        {
            "header": "Data Preprocessing",
            "sub": "Fusion & Temporal Buffer",
            "top_icon": "preprocess",
            "color": "#0F766E", # Dark Teal
            "light_color": "#F0FDFA",
            "border_color": "#14B8A6",
            "boxes": [
                {
                    "title": "Spatial & SLAM Fusion",
                    "lines": [
                        "• slam_toolbox 2D mapping",
                        "• robot_localization EKF",
                        "• Madgwick IMU orientation",
                        "• Global A* path extraction"
                    ]
                },
                {
                    "title": "Feature Engineering (8-D)",
                    "lines": [
                        "• [d_min, d_left, d_right, θ_pitch,",
                        "   σ²_tilt, v_odom, Δs_slip, η_rough]",
                        "• Min-Max normalization into",
                        "   bounded range [-1.0, +1.0]"
                    ]
                },
                {
                    "title": "Rolling Temporal Window",
                    "lines": [
                        "• FIFO History Buffer",
                        "• Window: 8 steps @ Δt = 0.1s",
                        "• Input Tensor: X ∈ ℝ^(1×8×8)",
                        "• Continuous sequence feed"
                    ]
                }
            ]
        },
        {
            "header": "LTC Neural Network",
            "sub": "Continuous-Time Dynamics",
            "top_icon": "ltc",
            "color": "#7C2D12", # Dark Rust
            "light_color": "#FFF7ED",
            "border_color": "#EA580C",
            "boxes": [
                {
                    "title": "Continuous-Time ODE",
                    "lines": [
                        "• dh(t)/dt = -[1/τ + f(x)]·h + f·A",
                        "• Dynamic state decay without",
                        "   rigid discretization steps",
                        "• τ = 1.0s, adaptive response"
                    ]
                },
                {
                    "title": "Stateful Step Formulation",
                    "lines": [
                        "• decay = exp(-Δt / τ)",
                        "• h_t = decay ⊙ h_(t-1) +",
                        "   (1-decay) ⊙ tanh(Wx_t + Uh + b)",
                        "• Preserves long temporal context"
                    ]
                },
                {
                    "title": "LTC Configuration",
                    "lines": [
                        "• LTC units: N = 32 hidden states",
                        "• Input features: 8 channels",
                        "• Recurrent weights: U ∈ ℝ^(32×32)",
                        "• Persistent memory across steps"
                    ]
                }
            ]
        },
        {
            "header": "Dense Projection",
            "sub": "SHMS-Optimized MLP",
            "top_icon": "dense",
            "color": "#431407", # Deep Brown / Amber
            "light_color": "#FEF3C7",
            "border_color": "#D97706",
            "boxes": [
                {
                    "title": "Dense Layer 1",
                    "lines": [
                        "• z₁ = ReLU(W₁·h_t + b₁)",
                        "• Dimension: 32 → 32 units",
                        "• Dropout: 0.10 (training)",
                        "• Extracts non-linear hazards"
                    ]
                },
                {
                    "title": "Dense Layer 2 & Readout",
                    "lines": [
                        "• z₂ = ReLU(W₂·z₁ + b₂): 32 → 8",
                        "• Output: y_pred = W₃·z₂ + b₃",
                        "• Centered neutral bias: b₃ = 0.50",
                        "• Stable straight nominal line"
                    ]
                },
                {
                    "title": "SHMS Meta-Optimization",
                    "lines": [
                        "• Snail Heuristic Search (SHMS)",
                        "• Optimized lr: η = 4.31×10⁻³",
                        "• Evaluated 31 configurations",
                        "• Validation loss: MSE = 0.0102"
                    ]
                }
            ]
        },
        {
            "header": "TinyML INT8 Quant.",
            "sub": "Post-Training Quantization",
            "top_icon": "tinyml",
            "color": "#14532D", # Dark Forest Green
            "light_color": "#F0FDF4",
            "border_color": "#16A34A",
            "boxes": [
                {
                    "title": "Quantization Scheme",
                    "lines": [
                        "• Symmetric 8-bit Integer (INT8)",
                        "• q = clamp(round(y/s) + z, -128, 127)",
                        "• Weights: INT8, Biases: INT32",
                        "• Minimal accuracy drop (&lt;0.4%)"
                    ]
                },
                {
                    "title": "TFLite Edge Compilation",
                    "lines": [
                        "• Converted to model_int8.tflite",
                        "• Binary model footprint: 23.4 KB",
                        "• Fits entirely into L1/L2 cache",
                        "• Zero external runtime deps"
                    ]
                },
                {
                    "title": "Edge Platform Budget",
                    "lines": [
                        "• Executed on Raspberry Pi 5",
                        "• ARM NEON SIMD vectorization",
                        "• Latency: 1.82 ms / inference",
                        "• CPU load &lt; 5%, Power ~2.7W"
                    ]
                }
            ]
        },
        {
            "header": "Adaptive Actuation",
            "sub": "Dual-Mode Control Loop",
            "top_icon": "actuation",
            "color": "#4C1D95", # Dark Violet
            "light_color": "#FAF5FF",
            "border_color": "#7C3AED",
            "boxes": [
                {
                    "title": "Tri-State Command Mapper",
                    "lines": [
                        "• y_pred &lt; 0.40  → Turn Left (-1.0)",
                        "• 0.40 ≤ y &lt; 0.60 → Drive Forward",
                        "• y_pred ≥ 0.60  → Turn Right (+1.0)",
                        "• Safe deadband thresholding"
                    ]
                },
                {
                    "title": "Dynamic Hazard Regulation",
                    "lines": [
                        "• Speed headroom modulation:",
                        "   v = v_ref · (1 - 0.35 · hazard)",
                        "• Steering chatter damping",
                        "• 100% obstacle clearance"
                    ]
                },
                {
                    "title": "Dual-Mode Output (/cmd_vel)",
                    "lines": [
                        "• 4WD Differential Ground Drive",
                        "• 2-Wheel Dynamic Balancing",
                        "   (engaged if θ_tilt &gt; 0.25 rad)",
                        "• Dual H-Bridge PWM Motor Control"
                    ]
                }
            ]
        }
    ]

    # Build SVG content
    svg_parts = []
    svg_parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" height="100%" style="background:#FFFFFF; font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif;">')

    # Definitions (markers, gradients, filters)
    svg_parts.append('''
    <defs>
      <!-- Arrow markers -->
      <marker id="arrow-horiz" markerWidth="10" markerHeight="10" refX="7" refY="3.5" orient="auto">
        <polygon points="0 0, 8 3.5, 0 7" fill="#475569" />
      </marker>
      <marker id="arrow-down" markerWidth="10" markerHeight="10" refX="3.5" refY="7" orient="auto">
        <polygon points="0 0, 7 0, 3.5 8" fill="#64748B" />
      </marker>

      <!-- Drop shadow for publication style -->
      <filter id="card-shadow" x="-5%" y="-5%" width="110%" height="110%" filterUnits="userSpaceOnUse">
        <feDropShadow dx="0" dy="2" stdDeviation="3" flood-opacity="0.08" flood-color="#0F172A" />
      </filter>
    </defs>
    ''')

    # Title Banner (IEEE Clean Header)
    svg_parts.append(f'''
    <g id="paper-header">
      <text x="{width // 2}" y="32" text-anchor="middle" font-size="20" font-weight="700" fill="#0F172A" letter-spacing="-0.3">
        Real-Time Edge Architecture: Non-YOLO Liquid Time-Constant (LTC) Network with TinyML INT8 on BeetleBot
      </text>
      <text x="{width // 2}" y="48" text-anchor="middle" font-size="12" font-weight="500" fill="#64748B">
        Continuous-Time Recurrent Dynamics • SHMS Hyperparameter Optimization • On-Device ROS 2 Humble Navigation Pipeline
      </text>
    </g>
    ''')

    # Draw Horizontal Flow Arrows between Top Stage Cards
    for i in range(cols - 1):
        x1 = margin_x + i * (col_w + gap_x) + col_w + 3
        x2 = margin_x + (i + 1) * (col_w + gap_x) - 3
        svg_parts.append(f'''
        <line x1="{x1}" y1="{arrow_y}" x2="{x2}" y2="{arrow_y}" stroke="#475569" stroke-width="2.5" marker-end="url(#arrow-horiz)" />
        ''')

    # Helper for drawing vector icons
    def get_icon_svg(icon_type, cx, cy):
        if icon_type == "sensors":
            return f'''
            <circle cx="{cx}" cy="{cy}" r="18" fill="#DBEAFE" stroke="#2563EB" stroke-width="2" />
            <circle cx="{cx}" cy="{cy}" r="11" fill="none" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="3,2" />
            <circle cx="{cx}" cy="{cy}" r="4" fill="#1D4ED8" />
            <line x1="{cx}" y1="{cy}" x2="{cx+13}" y2="{cy-11}" stroke="#DC2626" stroke-width="2" />
            '''
        elif icon_type == "preprocess":
            return f'''
            <circle cx="{cx-7}" cy="{cy}" r="12" fill="#CCFBF1" stroke="#0D9488" stroke-width="2" />
            <circle cx="{cx-7}" cy="{cy}" r="4" fill="#0F766E" />
            <circle cx="{cx+8}" cy="{cy+5}" r="9" fill="#CCFBF1" stroke="#0D9488" stroke-width="1.8" />
            <circle cx="{cx+8}" cy="{cy+5}" r="3" fill="#0F766E" />
            '''
        elif icon_type == "ltc":
            return f'''
            <circle cx="{cx}" cy="{cy}" r="17" fill="#FFEDD5" stroke="#EA580C" stroke-width="2" />
            <path d="M {cx-10} {cy+4} C {cx-8} {cy-12}, {cx+8} {cy-12}, {cx+10} {cy+4}" fill="none" stroke="#C2410C" stroke-width="2.5" />
            <path d="M {cx+10} {cy+4} L {cx+13} {cy-1} M {cx+10} {cy+4} L {cx+6} {cy}" stroke="#C2410C" stroke-width="2" />
            <text x="{cx}" y="{cy+8}" text-anchor="middle" font-size="10" font-weight="bold" fill="#7C2D12">τ</text>
            '''
        elif icon_type == "dense":
            return f'''
            <rect x="{cx-17}" y="{cy-17}" width="34" height="34" rx="6" fill="#FEF3C7" stroke="#D97706" stroke-width="2" />
            <circle cx="{cx-9}" cy="{cy-8}" r="3" fill="#B45309" />
            <circle cx="{cx-9}" cy="{cy}" r="3" fill="#B45309" />
            <circle cx="{cx-9}" cy="{cy+8}" r="3" fill="#B45309" />
            <circle cx="{cx+9}" cy="{cy-5}" r="3" fill="#B45309" />
            <circle cx="{cx+9}" cy="{cy+5}" r="3" fill="#B45309" />
            <line x1="{cx-6}" y1="{cy-8}" x2="{cx+6}" y2="{cy-5}" stroke="#D97706" stroke-width="1.2" />
            <line x1="{cx-6}" y1="{cy}" x2="{cx+6}" y2="{cy-5}" stroke="#D97706" stroke-width="1.2" />
            <line x1="{cx-6}" y1="{cy}" x2="{cx+6}" y2="{cy+5}" stroke="#D97706" stroke-width="1.2" />
            <line x1="{cx-6}" y1="{cy+8}" x2="{cx+6}" y2="{cy+5}" stroke="#D97706" stroke-width="1.2" />
            '''
        elif icon_type == "tinyml":
            return f'''
            <rect x="{cx-14}" y="{cy-14}" width="28" height="28" rx="4" fill="#DCFCE7" stroke="#16A34A" stroke-width="2" />
            <rect x="{cx-8}" y="{cy-8}" width="16" height="16" fill="#15803D" />
            <text x="{cx}" y="{cy+4}" text-anchor="middle" font-size="9" font-weight="900" fill="#FFFFFF">8</text>
            <line x1="{cx-10}" y1="{cy-16}" x2="{cx-10}" y2="{cy-14}" stroke="#16A34A" stroke-width="2" />
            <line x1="{cx}" y1="{cy-16}" x2="{cx}" y2="{cy-14}" stroke="#16A34A" stroke-width="2" />
            <line x1="{cx+10}" y1="{cy-16}" x2="{cx+10}" y2="{cy-14}" stroke="#16A34A" stroke-width="2" />
            <line x1="{cx-10}" y1="{cy+14}" x2="{cx-10}" y2="{cy+16}" stroke="#16A34A" stroke-width="2" />
            <line x1="{cx}" y1="{cy+14}" x2="{cx}" y2="{cy+16}" stroke="#16A34A" stroke-width="2" />
            <line x1="{cx+10}" y1="{cy+14}" x2="{cx+10}" y2="{cy+16}" stroke="#16A34A" stroke-width="2" />
            '''
        elif icon_type == "actuation":
            return f'''
            <rect x="{cx-12}" y="{cy-14}" width="24" height="28" rx="4" fill="#EDE9FE" stroke="#7C3AED" stroke-width="2" />
            <rect x="{cx-16}" y="{cy-10}" width="4" height="20" rx="1" fill="#4C1D95" />
            <rect x="{cx+12}" y="{cy-10}" width="4" height="20" rx="1" fill="#4C1D95" />
            <path d="M {cx} {cy+6} L {cx} {cy-8}" stroke="#7C3AED" stroke-width="2" />
            <polygon points="{cx-4} {cy-7}, {cx+4} {cy-7}, {cx} {cy-12}" fill="#7C3AED" />
            '''
        return ""

    # Render Columns
    for col_idx, col in enumerate(columns_data):
        x = margin_x + col_idx * (col_w + gap_x)
        center_x = x + col_w // 2

        # 1. Top Stage Card
        svg_parts.append(f'''
        <g id="col-header-{col_idx}">
          <rect x="{x}" y="{top_y}" width="{col_w}" height="{top_h}" rx="8" fill="{col['light_color']}" stroke="{col['border_color']}" stroke-width="2" filter="url(#card-shadow)" />
          
          <!-- Stage Title Banner -->
          <rect x="{x}" y="{top_y}" width="{col_w}" height="28" rx="8" fill="{col['color']}" />
          <rect x="{x}" y="{top_y+16}" width="{col_w}" height="12" fill="{col['color']}" />
          <text x="{center_x}" y="{top_y+19}" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF" letter-spacing="0.2">
            {escape(col['header'])}
          </text>

          <!-- Icon -->
          {get_icon_svg(col['top_icon'], center_x, top_y + 64)}

          <!-- Subtitle / role -->
          <text x="{center_x}" y="{top_y + 104}" text-anchor="middle" font-size="11" font-weight="600" fill="{col['color']}">
            {escape(col['sub'])}
          </text>
        </g>
        ''')

        # Arrow from Top Card to First Child Box
        first_box_y = top_y + top_h + 30
        svg_parts.append(f'''
        <line x1="{center_x}" y1="{top_y + top_h}" x2="{center_x}" y2="{first_box_y - 2}" stroke="#64748B" stroke-width="2" marker-end="url(#arrow-down)" />
        ''')

        # 2. Vertical Cascading Component Boxes
        curr_y = first_box_y
        box_h = 200
        box_gap = 26

        for b_idx, box in enumerate(col['boxes']):
            b_y = curr_y + b_idx * (box_h + box_gap)

            # Box container
            svg_parts.append(f'''
            <g id="box-{col_idx}-{b_idx}">
              <rect x="{x}" y="{b_y}" width="{col_w}" height="{box_h}" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5" filter="url(#card-shadow)" />
              
              <!-- Component Title Header -->
              <rect x="{x}" y="{b_y}" width="{col_w}" height="26" rx="6" fill="{col['light_color']}" stroke="{col['border_color']}" stroke-width="1" />
              <rect x="{x}" y="{b_y+16}" width="{col_w}" height="10" fill="{col['light_color']}" />
              <line x1="{x}" y1="{b_y+26}" x2="{x+col_w}" y2="{b_y+26}" stroke="{col['border_color']}" stroke-width="1" />
              <text x="{center_x}" y="{b_y+18}" text-anchor="middle" font-size="11" font-weight="700" fill="{col['color']}">
                {escape(box['title'])}
              </text>
            ''')

            # Box Text lines
            line_start_y = b_y + 46
            for l_idx, line in enumerate(box['lines']):
                ly = line_start_y + l_idx * 19
                font_weight = "500"
                font_fill = "#1E293B"
                if "•" in line:
                    font_weight = "600" if l_idx == 0 else "500"
                if "Latency:" in line or "100% obstacle" in line or "Validation loss:" in line or "INT8" in line:
                    font_fill = col['color']
                    font_weight = "700"
                
                # Check if already has entity or needs escaping
                safe_line = line
                if "&" in safe_line and not any(safe_line.find(ent) != -1 for ent in ["&amp;", "&lt;", "&gt;"]):
                    safe_line = escape(safe_line)
                elif "<" in safe_line or ">" in safe_line:
                    safe_line = safe_line.replace("<", "&lt;").replace(">", "&gt;")

                svg_parts.append(f'''
                <text x="{x + 12}" y="{ly}" font-size="10" font-weight="{font_weight}" fill="{font_fill}">
                  {safe_line}
                </text>
                ''')

            svg_parts.append('</g>')

            # Arrow between consecutive vertical boxes
            if b_idx < len(col['boxes']) - 1:
                next_y = b_y + box_h
                svg_parts.append(f'''
                <line x1="{center_x}" y1="{next_y}" x2="{center_x}" y2="{next_y + box_gap - 2}" stroke="#94A3B8" stroke-width="1.8" marker-end="url(#arrow-down)" />
                ''')

    # Bottom Footer Summary Legend (IEEE Standard Note)
    svg_parts.append(f'''
    <g id="paper-footer">
      <rect x="{margin_x}" y="{height - 52}" width="{width - 2 * margin_x}" height="40" rx="6" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1" />
      <text x="{width // 2}" y="{height - 28}" text-anchor="middle" font-size="11" font-weight="600" fill="#475569">
        Fig. 1. End-to-end edge robotics architecture showing sensory acquisition, continuous-time LTC neural inference, SHMS hyperparameter search, INT8 TinyML quantization, and real-time dual-mode actuation on Raspberry Pi 5 under ROS 2 Humble.
      </text>
    </g>
    ''')

    svg_parts.append('</svg>')
    return '\n'.join(svg_parts)

def main():
    out_dir = Path("paper/images")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "system_architecture.svg"
    
    svg_content = generate_svg()
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_content)
    
    # Validate XML with ElementTree
    try:
        ET.parse(svg_path)
        print(f"SUCCESS: SVG is valid XML! File: {svg_path} ({len(svg_content)} bytes)")
    except Exception as e:
        print(f"ERROR: XML validation failed: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
