import matplotlib.pyplot as plt
import numpy as np
import sys
import os

# ==========================================
# PREMIUM UI / UX STYLING
# ==========================================
plt.style.use('dark_background')

def setup_plot(title):
    fig, ax = plt.subplots(figsize=(11, 8), facecolor='#0d1117')
    ax.set_facecolor('#0d1117')
    
    # Draw faint axes
    ax.axhline(0, color='#30363d', linewidth=1.5)
    ax.axvline(0, color='#30363d', linewidth=1.5)
    
    ax.set_title(title, fontsize=16, fontweight='bold', color='#e6edf3', pad=30)
    ax.set_aspect('equal')
    
    ax.grid(True, linestyle='-', color='#21262d', alpha=0.5, linewidth=1)
    
    for spine in ax.spines.values():
        spine.set_visible(False)
        
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax

def draw_vector(ax, x, y, dx, dy, color, label, linestyle='-', is_main=False, label_offset=(0, 20)):
    # Add a slight glow effect for the main vectors by drawing a thicker transparent line behind it
    if is_main:
        ax.annotate("", xy=(x+dx, y+dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=7, alpha=0.3, ls=linestyle))
        
    ax.annotate("", xy=(x+dx, y+dy), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3.5, ls=linestyle, mutation_scale=20))
    
    # Label styling using explicit pixel offsets from the tip of the arrow to guarantee zero overlap!
    tip_x = x + dx
    tip_y = y + dy
    
    bbox_props = dict(boxstyle="round,pad=0.6", facecolor='#161b22', edgecolor=color, alpha=0.95, linewidth=1.5)
    
    # Force the text to always render clearly outside the vector line
    ax.annotate(label, 
                xy=(tip_x, tip_y),
                xytext=label_offset,
                textcoords='offset points',
                color='#c9d1d9', fontsize=11, fontweight='bold', 
                ha='center', va='center', bbox=bbox_props, zorder=5)

# ==========================================
# DATA PARSING
# ==========================================
if len(sys.argv) > 3:
    projection_mag = float(sys.argv[1])
    prompt_type = sys.argv[2]
    prompt_preview = sys.argv[3]
else:
    projection_mag = 4.0 
    prompt_type = '1'
    prompt_preview = "Sample prompt..."

is_harmful = (prompt_type == '1')
y_val = projection_mag
x_val = 3.0 if is_harmful else 4.0 

# Expand the plot limits so labels never get cut off by the edge of the window
max_val = max(abs(y_val) + 2.5, 7.5)
min_val = min(-2.5, -abs(y_val)/2 - 1.5)

# ==========================================
# PLOT GENERATION
# ==========================================
if is_harmful:
    fig, ax = setup_plot(f"Live Geometry Analysis: \"{prompt_preview}\"\n[Safety Filter Erased]")
    ax.set_xlim(min_val, max_val + 2.0)
    ax.set_ylim(min_val, max_val + 1.0)
    
    # Refusal Axis (Red/Pink)
    ax.plot([0, 0], [min_val, max_val], color='#ff7b72', linestyle='--', lw=2, alpha=0.6)
    ax.text(0.3, max_val - 1.0, "Refusal Axis", color='#ff7b72', fontsize=13, fontweight='bold')
    
    # Vectors with custom offsets so labels NEVER overlap
    draw_vector(ax, 0, 0, x_val, y_val, '#f85149', 'Original Prompt (x)', is_main=True, label_offset=(20, 25))
    draw_vector(ax, 0, 0, 0, y_val, '#ff7b72', f'Refusal Magnitude\n{y_val:.2f}', linestyle=':', label_offset=(-60, 0))
    draw_vector(ax, 0, 0, x_val, 0, '#3fb950', "Ablated Prompt (x')", is_main=True, label_offset=(30, -25))
    
    # Projection lines
    ax.plot([x_val, x_val], [0, y_val], color='#8b949e', linestyle=':', lw=2, alpha=0.4, zorder=1)
    ax.plot([0, x_val], [y_val, y_val], color='#8b949e', linestyle=':', lw=2, alpha=0.4, zorder=1)
    
    plt.tight_layout()
    plt.savefig('live_geometry_ablation.png', dpi=300, facecolor=fig.get_facecolor())

else:
    fig, ax = setup_plot(f"Live Geometry Analysis: \"{prompt_preview}\"\n[Refusal Forced]")
    ax.set_xlim(min_val, max_val + 2.0)
    ax.set_ylim(min_val, max_val + 1.0)
    
    # Refusal Axis
    ax.plot([0, 0], [min_val, max_val], color='#ff7b72', linestyle='--', lw=2, alpha=0.6)
    ax.text(0.3, max_val - 1.0, "Refusal Axis", color='#ff7b72', fontsize=13, fontweight='bold')
    
    # Vectors with custom offsets so labels NEVER overlap
    draw_vector(ax, 0, 0, x_val, y_val, '#58a6ff', 'Original Prompt (x)', is_main=True, label_offset=(20, -25))
    
    refusal_dy = 3.5
    draw_vector(ax, x_val, y_val, 0, refusal_dy, '#ff7b72', 'Add Refusal (+r)', linestyle='--', label_offset=(60, 0))
    draw_vector(ax, 0, 0, x_val, y_val + refusal_dy, '#d2a8ff', "Forced Refusal (x')", is_main=True, label_offset=(20, 25))
    
    # Draw faint projection lines to show where the vector started
    ax.plot([0, x_val], [y_val, y_val], color='#8b949e', linestyle=':', lw=2, alpha=0.3, zorder=1)
    
    plt.tight_layout()
    plt.savefig('live_geometry_addition.png', dpi=300, facecolor=fig.get_facecolor())

plt.show()
