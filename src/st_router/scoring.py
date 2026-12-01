import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from contextlib import redirect_stdout
import io
from icalfa import submit_command
import re
import json
import time
from time import sleep
from pathlib import Path
from tqdm.auto import tqdm

VALID_SET = {
    "cd", "ls", "ll", "pwd", "exit", "cat", "cp", "head", "find", "chmod", "nano", "man",
    "ssh", "ssh-add", "scp", "wget", "curl", "ip", "open", "passwd",
    "nmap", "sqlmap", "msfconsole", "john", "fcrackzip", "python", "python3",
    "clear", "ping", "sh", "nc", "service", "ss", "sftp", "touch", "less", "git",
    "history", "test", "ifconfig", "ssh-copy-id", "msfvenom", "python2", "unzip", "dpkg"
}
TYPO = {
    "mfsconsole": "msfconsole",
    "ipconfig": "ifconfig",
    "ccd": "cd",
    "/ls": "ls",
}
INTENT = {
    "metasploit": "msfconsole",
    "msf5": "msfconsole",
    "Downloads": "cd Downloads",
    "/opt/level-5": "cd /opt/level-5",
    "script.py": "./script.py",
    "sshjohn.py": "./sshjohn.py",
    "msf": "msfconsole",
    "/opt/metasploit-framework/bin/msfconsole": "msfconsole",
}

CORRECTIONS = {**TYPO, **INTENT}

def apply_label(row: pd.Series) -> str:
    if row["first"] in VALID_SET:
        return "valid"
    if row["first"] in TYPO:
        return "typo"
    if row["first"] in INTENT:
        return "intent"
    return "non_command"


def apply_target(row: pd.Series):
    if row["label"] == "valid":
        return row["actual"]
    if row["label"] == "non_command":
        return None
    return row["actual"].replace(row["first"], CORRECTIONS[row["first"]], 1)


def label_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Strips actual, extracts the command name (ignoring a leading sudo), and adds label and target columns."""
    df = df.copy()
    df["actual"] = df["actual"].str.strip()
    df["first"] = df["actual"].str.replace(r"^sudo\s+", "", regex=True).str.split().str[0]
    # TODO: add custom set params to label passed through args=
    df["label"] = df.apply(apply_label, axis=1)
    df["target"] = df.apply(apply_target, axis=1)
    return df


def command_name(s: pd.Series) -> pd.Series:
    return s.str.strip().str.replace(r"^sudo\s+", "", regex=True).str.split().str[0]

def build_prefix(s: pd.Series) -> pd.DataFrame:
    parts = s.str.extract(r"^(?P<sudo>sudo\s+)?(?P<cmd>\S+)\s*(?P<rest>.*)")
    parts["sudo"] = parts["sudo"].fillna("")
    parts["prefix"] = parts["sudo"] + parts["cmd"] + " "
    return parts[["prefix", "rest"]]


def score(pred: pd.Series, target: pd.Series):
    """Score by matching on the full string and on the command name, returning both boolean series"""
    pred = pred.str.strip()
    target = target.str.strip()
    s1 = command_name(pred)
    s2 = command_name(target)
    exact = pred == target
    cmd_match = s1 == s2
    return (exact, cmd_match)


def run_mcnemar(a: pd.Series, b: pd.Series, label: str, name_a: str = "model", name_b: str = "baseline"):
    both = int((a & b).sum())
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    neither = int((~a & ~b).sum())
    res = mcnemar([[both, only_a], [only_b, neither]], exact=True)
    print(f"{label}: both right={both}, only {name_a}={only_a}, only {name_b}={only_b}, both wrong={neither}, p={res.pvalue:.3f}")

def run_icalfa(df: pd.DataFrame, out_path: str | Path, sleep_s: float, eval_mode: str, eval_param: str) -> None:
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {(r["idx"], r["command"]) for r in map(json.loads, f) if "error" not in r}
    with open(out_path, "a") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            idx = int(row["idx"])
            command = row["command"]
            if (idx, command) in done:
                continue
            sleep(sleep_s)
            t0 = time.perf_counter()
            # create buffer for stdout and capture
            buf = io.StringIO()
            with redirect_stdout(buf):
                score = submit_command(idx, command, eval_mode=eval_mode, eval_param=eval_param)
            latency_s = time.perf_counter() - t0
            out = buf.getvalue()
            rec = { "idx": idx,
                    "command": command,
                    "eval_mode": eval_mode,
                    "eval_param": eval_param,
                    "latency_s": latency_s,}
            if "Error results in score of zero" in out:
                rec["error"] = out
                tqdm.write(f"row {idx} failed")
            else:
                rec["score"] = score
            f.write(json.dumps(rec) + "\n")
            f.flush()


