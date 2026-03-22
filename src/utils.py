"""
Utility functions for mathematical reasoning evaluation.
"""

import json
import os
from typing import Dict, List, Any, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def save_json(data: Any, filepath: str, indent: int = 2):
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(filepath: str) -> Any:
    """Load data from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_dir(path: str):
    """Ensure directory exists."""
    os.makedirs(path, exist_ok=True)


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def format_number(num: float, precision: int = 2) -> str:
    """Format number with specified precision."""
    return f"{num:.{precision}f}"


def create_comparison_table(results: Dict[str, Dict[str, Any]], 
                           metrics: List[str] = None) -> str:
    """
    Create a markdown comparison table.
    
    Args:
        results: Dictionary of results
        metrics: List of metrics to include
        
    Returns:
        Markdown table string
    """
    metrics = metrics or ['accuracy', 'cei_score', 'avg_time', 'avg_length']
    
    # Header
    header = "| Model | " + " | ".join(m.replace('_', ' ').title() for m in metrics) + " |"
    separator = "|" + "|".join(["-" * 15 for _ in range(len(metrics) + 1)]) + "|"
    
    # Rows
    rows = []
    for model, data in results.items():
        row = f"| {model} |"
        for metric in metrics:
            value = data.get(metric, 0)
            if isinstance(value, float):
                row += f" {value:.2f} |"
            else:
                row += f" {value} |"
        rows.append(row)
    
    return "\n".join([header, separator] + rows)


def plot_model_comparison(results: Dict[str, Dict[str, Any]], 
                         save_path: str = None,
                         figsize: tuple = (12, 8)):
    """
    Plot model comparison charts.
    
    Args:
        results: Dictionary of results
        save_path: Path to save figure
        figsize: Figure size
    """
    models = list(results.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    # Accuracy
    ax = axes[0, 0]
    accuracies = [results[m].get('accuracy', 0) * 100 for m in models]
    colors = plt.cm.RdYlGn(np.array(accuracies) / 100)
    bars = ax.bar(models, accuracies, color=colors)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy Comparison')
    ax.set_ylim(0, 100)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # CEI Score
    ax = axes[0, 1]
    cei_scores = [results[m].get('cei_score', 0) for m in models]
    colors = plt.cm.RdYlGn(np.array(cei_scores) / max(cei_scores) if max(cei_scores) > 0 else [0.5] * len(cei_scores))
    bars = ax.bar(models, cei_scores, color=colors)
    ax.set_ylabel('CEI Score')
    ax.set_title('Comprehensive Efficiency Index')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Average Time
    ax = axes[1, 0]
    times = [results[m].get('avg_time', 0) for m in models]
    bars = ax.bar(models, times, color='skyblue')
    ax.set_ylabel('Time (seconds)')
    ax.set_title('Average Response Time')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # Response Length
    ax = axes[1, 1]
    lengths = [results[m].get('avg_length', 0) for m in models]
    bars = ax.bar(models, lengths, color='lightcoral')
    ax.set_ylabel('Characters')
    ax.set_title('Average Response Length')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    return fig


def plot_cei_breakdown(results: Dict[str, Dict[str, Any]],
                      save_path: str = None,
                      figsize: tuple = (10, 6)):
    """
    Plot CEI score breakdown.
    
    Args:
        results: Dictionary of results
        save_path: Path to save figure
        figsize: Figure size
    """
    models = list(results.keys())
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Data for stacked bar
    accuracy_contrib = [results[m].get('accuracy', 0) * 100 for m in models]
    speed_contrib = [results[m].get('tokens_per_second', 0) for m in models]
    
    x = np.arange(len(models))
    width = 0.6
    
    # Create stacked bar
    bars1 = ax.bar(x, accuracy_contrib, width, label='Accuracy Base', color='steelblue')
    bars2 = ax.bar(x, speed_contrib, width, bottom=accuracy_contrib, 
                   label='Speed Bonus', color='lightgreen')
    
    ax.set_ylabel('Score Components')
    ax.set_title('CEI Score Breakdown')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_prompt_method_comparison(results: Dict[str, Dict[str, Any]],
                                  save_path: str = None,
                                  figsize: tuple = (14, 6)):
    """
    Plot comparison across prompt methods.
    
    Args:
        results: Dictionary with keys like 'model_method_dataset'
        save_path: Path to save figure
        figsize: Figure size
    """
    # Organize data by model and method
    model_method_data = {}
    
    for key, data in results.items():
        parts = key.split('_')
        model = parts[0]
        method = '_'.join(parts[1:-1])  # Handle multi-word methods
        
        if model not in model_method_data:
            model_method_data[model] = {}
        
        model_method_data[model][method] = data
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Accuracy by method
    ax = axes[0]
    methods = set()
    for model_data in model_method_data.values():
        methods.update(model_data.keys())
    methods = sorted(methods)
    
    x = np.arange(len(methods))
    width = 0.25
    
    for i, (model, method_data) in enumerate(model_method_data.items()):
        accuracies = [method_data.get(m, {}).get('accuracy', 0) * 100 for m in methods]
        ax.bar(x + i * width, accuracies, width, label=model)
    
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy by Prompt Method')
    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.legend()
    
    # CEI by method
    ax = axes[1]
    for i, (model, method_data) in enumerate(model_method_data.items()):
        cei_scores = [method_data.get(m, {}).get('cei_score', 0) for m in methods]
        ax.bar(x + i * width, cei_scores, width, label=model)
    
    ax.set_ylabel('CEI Score')
    ax.set_title('CEI Score by Prompt Method')
    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, rotation=45, ha='right')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def generate_report(results: Dict[str, Any], 
                   output_path: str,
                   title: str = "Mathematical Reasoning Evaluation Report"):
    """
    Generate a comprehensive HTML report.
    
    Args:
        results: Evaluation results
        output_path: Output HTML file path
        title: Report title
    """
    html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>{title}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            background: white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .grade-S {{ color: #4CAF50; font-weight: bold; }}
        .grade-A {{ color: #8BC34A; font-weight: bold; }}
        .grade-B {{ color: #FFC107; font-weight: bold; }}
        .grade-C {{ color: #FF9800; font-weight: bold; }}
        .grade-D {{ color: #F44336; font-weight: bold; }}
        .metric {{
            display: inline-block;
            padding: 5px 10px;
            margin: 5px;
            background: #e3f2fd;
            border-radius: 4px;
        }}
        .summary-box {{
            background: white;
            padding: 20px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>
    
    <div class="summary-box">
        <h2>Executive Summary</h2>
        <p>This report presents the evaluation results of mathematical reasoning capabilities 
        across different small parameter language models using various prompting strategies.</p>
    </div>
"""
    
    # Add model rankings if available
    if 'model_rankings' in results:
        html += """
    <h2>Model Rankings</h2>
    <table>
        <tr>
            <th>Rank</th>
            <th>Model</th>
            <th>Average CEI</th>
            <th>Max CEI</th>
            <th>Grade</th>
        </tr>
"""
        for i, (model, scores) in enumerate(results['model_rankings'].items(), 1):
            avg_cei = scores.get('avg_cei', 0)
            max_cei = scores.get('max_cei', 0)
            
            if avg_cei >= 80:
                grade = 'S'
                grade_class = 'grade-S'
            elif avg_cei >= 60:
                grade = 'A'
                grade_class = 'grade-A'
            elif avg_cei >= 40:
                grade = 'B'
                grade_class = 'grade-B'
            elif avg_cei >= 20:
                grade = 'C'
                grade_class = 'grade-C'
            else:
                grade = 'D'
                grade_class = 'grade-D'
            
            html += f"""
        <tr>
            <td>{i}</td>
            <td>{model}</td>
            <td>{avg_cei:.2f}</td>
            <td>{max_cei:.2f}</td>
            <td class="{grade_class}">{grade}</td>
        </tr>
"""
        
        html += "    </table>"
    
    # Add detailed results
    if 'evaluations' in results:
        html += """
    <h2>Detailed Results</h2>
    <table>
        <tr>
            <th>Evaluation</th>
            <th>Accuracy</th>
            <th>CEI Score</th>
            <th>Avg Time (s)</th>
            <th>Tokens/sec</th>
        </tr>
"""
        for eval_key, metrics in results['evaluations'].items():
            accuracy = metrics.get('accuracy', 0) * 100
            cei = metrics.get('cei_score', 0)
            time = metrics.get('avg_time_per_problem', 0)
            tps = metrics.get('tokens_per_second', 0)
            
            html += f"""
        <tr>
            <td>{eval_key}</td>
            <td>{accuracy:.2f}%</td>
            <td>{cei:.2f}</td>
            <td>{time:.2f}</td>
            <td>{tps:.2f}</td>
        </tr>
"""
        
        html += "    </table>"
    
    html += """
    <div class="summary-box">
        <h2>CEI Score Explanation</h2>
        <p>The <strong>Comprehensive Efficiency Index (CEI)</strong> measures the balance 
        between performance (accuracy) and efficiency (speed, resource usage).</p>
        <ul>
            <li><strong>Grade S (80+):</strong> Excellent - High accuracy with high efficiency</li>
            <li><strong>Grade A (60-80):</strong> Good - Well balanced, production-ready</li>
            <li><strong>Grade B (40-60):</strong> Fair - Usable with optimization potential</li>
            <li><strong>Grade C (20-40):</strong> Poor - Marginally usable</li>
            <li><strong>Grade D (&lt;20):</strong> Very Poor - Not recommended</li>
        </ul>
    </div>
    
</body>
</html>
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"Report generated: {output_path}")
