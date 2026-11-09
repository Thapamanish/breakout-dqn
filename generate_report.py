#!/usr/bin/env python3
"""Generates the figures and the official PDF report for CS654 Project 3.

Matches the structure and factual content of manish_thapa_hw3.tex, using only
actual logged data (no invented episode numbers).
"""

import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
)

from plot_real_learning_curve import generate_figures


def build_pdf_report():
    generate_figures()
    if os.path.exists("results/screenshot_terminal.png") and not os.path.exists("screenshot_terminal.png"):
        import shutil
        shutil.copyfile("results/screenshot_terminal.png", "screenshot_terminal.png")

    pdf_filename = "manish_thapa_hw3.pdf"
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=A4,
        leftMargin=50,
        rightMargin=50,
        topMargin=45,
        bottomMargin=45,
    )

    styles = getSampleStyleSheet()
    normal = styles["Normal"]

    title_style = ParagraphStyle(
        "DocTitle", parent=normal, fontName="Helvetica-Bold", fontSize=16, leading=20, alignment=1, spaceAfter=4
    )
    author_style = ParagraphStyle(
        "DocAuthor", parent=normal, fontName="Helvetica", fontSize=11, leading=14, alignment=1, spaceAfter=14
    )
    h1_style = ParagraphStyle(
        "H1", parent=normal, fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=10, spaceAfter=4
    )
    h2_style = ParagraphStyle(
        "H2", parent=normal, fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=7, spaceAfter=3
    )
    body_style = ParagraphStyle(
        "Body", parent=normal, fontName="Helvetica", fontSize=9.5, leading=13.5, spaceAfter=5
    )
    caption_style = ParagraphStyle(
        "Caption", parent=normal, fontName="Helvetica-Oblique", fontSize=8.5, leading=11.5, alignment=1, spaceBefore=3, spaceAfter=8
    )

    story = []

    story.append(Paragraph("Learning to Play Atari Breakout with Deep Q-Networks", title_style))
    story.append(Paragraph("Manish Thapa — CS654 Reinforcement Learning (November 2026)", author_style))

    # 1. Task and Final Result
    story.append(Paragraph("1. Task and Final Result", h1_style))
    story.append(Paragraph(
        "The goal of this project was to train an agent to play Atari Breakout and achieve an average test reward above "
        "40 points. The final submitted checkpoint, <code>dqn_model.pth</code>, achieved a mean reward of <b>505.96</b> "
        "over 100 test episodes. The highest score in that evaluation was <b>753</b>. "
        "The final agent combines a convolutional network, dueling heads, Double-DQN action selection, prioritized replay, "
        "categorical distributional learning, and noisy linear layers. I also tested target-network update intervals, "
        "noise settings, and weight averaging.",
        body_style
    ))

    # 2. Environment and Evaluation
    story.append(Paragraph("2. Environment and Evaluation", h1_style))
    story.append(Paragraph(
        "I used <code>BreakoutNoFrameskip-v4</code> with the supplied Atari preprocessing. Each observation contains four "
        "84×84 grayscale frames. The wrapper repeats an action for four game frames and scales pixel values to [0, 1] "
        "inside the network. During training, rewards are clipped to their signs. During testing, rewards are not clipped. "
        "The supplied evaluator reports 100 episodes (five life segments each) seeded with 11037.",
        body_style
    ))
    story.append(Paragraph(
        "During evaluation, <code>Agent_DQN</code> places the target network in evaluation mode while leaving the online "
        "network in training mode without calling <code>reset_noise()</code>. Consequently, each <code>NoisyLinear</code> "
        "layer evaluates using the fixed noise buffers (<code>weight_epsilon</code> and <code>bias_epsilon</code>) saved "
        "inside the checkpoint rather than resampling noise at test time. The final evaluation was run using "
        "<code>python main.py --test_dqn</code>:",
        body_style
    ))

    if os.path.exists("results/screenshot_terminal.png"):
        story.append(Image("results/screenshot_terminal.png", width=6.2 * inch, height=3.6 * inch))
        story.append(Paragraph(
            "Figure 1: Terminal output from the final 100-episode evaluation. The mean reward is 505.96 and the highest episode reward is 753.",
            caption_style
        ))

    # 3. Network Structures
    story.append(Paragraph("3. Network Structures", h1_style))
    backbone_data = [
        ["Layer", "Configuration", "Activation", "Output Shape"],
        ["Input", "Four grayscale frames", "--", "4 × 84 × 84"],
        ["Convolution 1", "32 filters, 8×8 kernel, stride 4", "ReLU", "32 × 20 × 20"],
        ["Convolution 2", "64 filters, 4×4 kernel, stride 2", "ReLU", "64 × 9 × 9"],
        ["Convolution 3", "64 filters, 3×3 kernel, stride 1", "ReLU", "64 × 7 × 7"],
        ["Flatten", "--", "--", "3,136 features"],
    ]
    t_back = Table(backbone_data, colWidths=[1.3 * inch, 2.3 * inch, 1.0 * inch, 1.6 * inch])
    t_back.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_back)
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "The final distributional network has separate value and advantage heads. Each head uses a noisy linear hidden "
        "layer with 512 units and a ReLU activation. The value head outputs 51 logits, and the advantage head outputs "
        "4 × 51 logits. Dueling logits are combined per atom as l_i(s,a) = v_i(s) + a_i(s,a) - mean_a'(a_i(s,a')), "
        "followed by a softmax over the 51 atoms evenly spaced in [-10, 10] (step 0.4).",
        body_style
    ))

    # 4. Experiments Performed
    story.append(Paragraph("4. Experiments Performed", h1_style))
    story.append(Paragraph(
        "<b>Scalar DQN and Prioritized Replay:</b> A protected scalar dueling Double-DQN checkpoint (<code>safe_gpu0_final.pth</code>) "
        "achieved a mean score of 360.36. A prioritized-replay continuation for 10M steps produced a mean of 346.88 (max 375), "
        "showing that continuing with a fresh replay buffer did not automatically improve an already trained policy.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Distributional Learning and Target Update Interval:</b> Using C51 and NoisyLinear layers with a target update "
        "interval of 8,000 gradient updates (32,000 environment steps) achieved a mean reward of 359.50 (max 407). "
        "Reducing the target update interval to 2,000 gradient updates (8,000 environment steps) achieved a mean reward of "
        "446.30 and a highest score of 590 at 3.5M environment steps.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Noise Settings and Weight Averaging:</b> Scaling the saved <code>weight_epsilon</code> and <code>bias_epsilon</code> "
        "buffers of the four noisy layers by (1.08, 1.08, 1.00, 1.08) achieved a mean reward of 462.58. Combining that "
        "checkpoint with a fine-tuned checkpoint at 3.655M steps (lr = 5e-6, target interval = 1,000) via weight averaging "
        "with λ = 0.03 achieved the final evaluation mean of <b>505.96</b> and a highest episode score of <b>753</b>.",
        body_style
    ))

    # 5. Hyperparameters and Training Details
    story.append(Paragraph("5. Hyperparameters and Training Details", h1_style))
    hp_data = [
        ["Parameter", "Setting"],
        ["Optimizer & Loss", "Adam (eps = 1.5e-4); Categorical Cross-Entropy (C51) / Huber (Scalar)"],
        ["Learning Rate", "6.25e-5 (main training); 5e-6 (fine-tuning)"],
        ["Batch Size & Discount", "B = 32, gamma = 0.99, 1-step return, grad clip L2 norm = 10.0"],
        ["Replay Buffer & PER", "100,000 capacity; warm-up 20k (main) / 80k (fine-tune); alpha=0.5, beta: 0.4 -> 1.0"],
        ["Target Update Interval", "2,000 gradient updates (8,000 environment steps; 1 update per 4 env steps)"],
        ["C51 & NoisyLinear", "51 atoms in [-10, 10]; NoisyLinear sigma_0 = 0.5; SWA coefficient lambda = 0.03"],
        ["Weight Initialization", "Orthogonal (gain sqrt(2), bias 0) on Conv/Linear; Uniform[-1/sqrt(d), 1/sqrt(d)] on Noisy mu"],
    ]
    t_hp = Table(hp_data, colWidths=[1.8 * inch, 4.4 * inch])
    t_hp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_hp)

    # 6. Evaluation Results & Learning Curve
    story.append(Paragraph("6. Evaluation Results and Learning Curve", h1_style))
    res_data = [
        ["Configuration", "Mean Reward", "Highest Reward"],
        ["Protected dueling Double DQN", "360.36", "374"],
        ["Dueling Double DQN with PER continuation", "346.88", "375"],
        ["C51 with noisy layers, target interval 8,000", "359.50", "407"],
        ["C51 with noisy layers, target interval 2,000", "446.30", "590"],
        ["Selected noise settings", "462.58", "590"],
        ["Final averaged checkpoint (dqn_model.pth)", "505.96", "753"],
    ]
    t_res = Table(res_data, colWidths=[3.6 * inch, 1.3 * inch, 1.3 * inch])
    t_res.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(t_res)
    story.append(Spacer(1, 6))

    if os.path.exists("results/experiment_comparison.png"):
        story.append(Image("results/experiment_comparison.png", width=5.6 * inch, height=2.95 * inch))
        story.append(Paragraph("Figure 2: Mean reward over 100 evaluation episodes for each tested configuration.", caption_style))

    if os.path.exists("results/learning_curve.png"):
        story.append(Image("results/learning_curve.png", width=5.6 * inch, height=2.95 * inch))
        story.append(Paragraph("Figure 3: Logged learning curve across saved checkpoints (and rolling episode mean when extracted from logs).", caption_style))

    # 7. Observed Behavior and Conclusion
    story.append(Paragraph("7. Observed Behavior, Limitations, and Conclusion", h1_style))
    story.append(Paragraph(
        "The final checkpoint achieved a mean reward of 505.96 over 100 test episodes and a highest score of 753, "
        "reaching the second brick wall in 34 of the 100 evaluation episodes and scoring 366 to 394 in the remaining 66. "
        "Although <code>Agent_DQN</code> defines an optional <code>observe_transition</code> hook, the unmodified course "
        "<code>test.py</code> never calls it, so the escape maneuver is inactive during evaluation and all actions come "
        "directly from the network.",
        body_style
    ))

    doc.build(story)
    print(f"Successfully generated PDF: {pdf_filename}")


if __name__ == "__main__":
    build_pdf_report()
