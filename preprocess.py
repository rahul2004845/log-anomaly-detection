import re
import pandas as pd

def parse_log_line(line):
    pattern = r'^(\w{3}\s+\d+\s+\d+:\d+:\d+)\s+(\S+)\s+([^:]+):\s+(.*)$'
    m = re.match(pattern, line)
    if m:
        timestamp, host, process, message = m.groups()
        return timestamp, host, process, message
    else:
        return None, None, None, line

def load_log(path):
    with open(path, "r", errors="ignore") as f:
        lines = f.readlines()

    parsed = [parse_log_line(l.strip()) for l in lines]

    df = pd.DataFrame(parsed, columns=["timestamp", "host", "process", "message"])
    df.dropna(subset=["message"], inplace=True)
    return df

if __name__ == "__main__":
    df = load_log("data/auth.log")
    df.to_csv("processed.csv", index=False)
    print("Saved processed logs → processed.csv")
