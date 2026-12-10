from pathlib import Path
from agent import build_agent


def main():
    agent = build_agent()
    graph = agent.get_graph()

    # 1. Print raw Mermaid syntax (can always be pasted into mermaid.live)
    mermaid_code = graph.draw_mermaid()
    Path("agent_graph.mmd").write_text(mermaid_code, encoding="utf-8")
    print("Saved Mermaid source to agent_graph.mmd")

    # 2. Export PNG image directly
    try:
        graph.draw_mermaid_png(output_file_path="agent_graph.png")
        print("Saved visual diagram to agent_graph.png")
    except Exception as e:
        print(f"PNG export failed ({e}). Paste agent_graph.mmd into https://mermaid.live to export PNG/SVG.")


if __name__ == "__main__":
    main()