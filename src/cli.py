"""
Command-line interface for quick, no-server usage.

Examples:
    python -m src.cli "I absolutely loved the new update!"
    python -m src.cli --file reviews.txt --batch
    python -m src.cli --doc "Shipping was slow. But the product itself is great."
"""
import argparse
import json
import sys

from src.agent.sentiment_agent import get_agent


def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis AI Agent CLI")
    parser.add_argument("text", nargs="?", help="Text to analyze")
    parser.add_argument("--file", help="Path to a .txt file, one entry per line")
    parser.add_argument("--batch", action="store_true", help="Treat --file lines as a batch")
    parser.add_argument("--doc", help="Analyze as a multi-sentence document with sentence breakdown")
    parser.add_argument("--aspects", action="store_true", help="Include aspect-based sentiment")
    parser.add_argument("--no-emotion", action="store_true", help="Skip emotion detection")
    args = parser.parse_args()

    agent = get_agent()

    if args.doc:
        result = agent.analyze_document(args.doc)
        print(json.dumps(result, indent=2))
        return

    if args.file:
        with open(args.file) as f:
            lines = [line.strip() for line in f if line.strip()]
        if args.batch:
            results = agent.analyze_batch(lines, include_emotion=not args.no_emotion)
            print(json.dumps(results, indent=2))
        else:
            for line in lines:
                result = agent.analyze(line, include_emotion=not args.no_emotion, include_aspects=args.aspects)
                print(json.dumps(result, indent=2))
        return

    if not args.text:
        parser.print_help()
        sys.exit(1)

    result = agent.analyze(args.text, include_emotion=not args.no_emotion, include_aspects=args.aspects)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
