"""SSH/SFTP helper for the remote 2x5090 experiment server.

Usage examples (run with the moni conda python):
  python ssh_helper.py --cmd "nvidia-smi"
  python ssh_helper.py --cmd "ls /home/ubuntu" --timeout 120
  python ssh_helper.py --put local_path --remote_path /home/ubuntu/xxx
  python ssh_helper.py --get remote_path --local_path local_path

All commands run as user ubuntu@<HOST>:22 (default 36.103.199.229).
"""

import argparse
import json
import os
import posixpath
import sys

import paramiko

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_CREDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".ssh_creds.json")


def _load_creds():
    """Load remote credentials from the local (git-ignored) creds file."""
    try:
        with open(_CREDS_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


_CREDS = _load_creds()
HOST = os.environ.get("MATHQWEN_REMOTE_HOST") or _CREDS.get("host", "36.103.199.229")
USER = os.environ.get("MATHQWEN_REMOTE_USER") or _CREDS.get("user", "ubuntu")
PASSWORD = os.environ.get("MATHQWEN_REMOTE_PASSWORD") or _CREDS.get("password", "")
PORT = int(os.environ.get("MATHQWEN_REMOTE_PORT") or _CREDS.get("port", 22))


def get_client(host=HOST, port=PORT, user=USER, password=PASSWORD):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        host,
        port=port,
        username=user,
        password=password,
        timeout=30,
        banner_timeout=30,
        auth_timeout=30,
    )
    return client


def run_cmd(client, cmd, timeout=3600, stream=True):
    """Run a remote shell command and stream output."""
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout, get_pty=True)
    out_lines = []
    raw = stdout.channel.makefile("rb")
    for line in raw:
        line = line.decode("utf-8", errors="replace")
        out_lines.append(line)
        if stream:
            sys.stdout.write(line)
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return "".join(out_lines), err, rc


def put_file(client, local_path, remote_path, progress=True):
    sftp = client.open_sftp()
    remote_dir = posixpath.dirname(remote_path)
    try:
        sftp.stat(remote_dir)
    except FileNotFoundError:
        _mkdir_p(sftp, remote_dir)

    def cb(done, total):
        if progress and total:
            pct = done * 100 // total
            sys.stdout.write(f"\r  {remote_path}: {pct}%")
            if done == total:
                sys.stdout.write("\n")

    sftp.put(local_path, remote_path, callback=cb)
    sftp.close()


def get_file(client, remote_path, local_path):
    sftp = client.open_sftp()
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    sftp.get(remote_path, local_path)
    sftp.close()


def _mkdir_p(sftp, remote_dir):
    parts = [p for p in remote_dir.split("/") if p]
    cur = ""
    for p in parts:
        cur = cur + "/" + p
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", help="remote command to run")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"))
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"))
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--user", default=USER)
    ap.add_argument("--password", default=PASSWORD)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()

    client = get_client(host=args.host, port=args.port, user=args.user, password=args.password)
    try:
        if args.put:
            put_file(client, args.put[0], args.put[1])
            print(f"uploaded {args.put[0]} -> {args.put[1]}")
        elif args.get:
            get_file(client, args.get[0], args.get[1])
            print(f"downloaded {args.get[0]} -> {args.get[1]}")
        elif args.cmd:
            out, err, rc = run_cmd(client, args.cmd, timeout=args.timeout, stream=not args.no_stream)
            sys.stderr.write(err)
            sys.exit(rc)
        else:
            ap.error("need --cmd or --put or --get")
    finally:
        client.close()


if __name__ == "__main__":
    main()
