"""Generate a small offline parser fixture entirely in memory."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

eth = bytes(12) + b"\x08\x00"
udp = struct.pack("!4H", 1111, 2222, 8, 0)


def ip(payload, protocol=17, fragment=0, options=b""):
    # Dummy checksums. This is a parser fixture, never sent to the network.
    return struct.pack("!BBHHHBBHII", 0x45+len(options)//4, 0,
                       20+len(options)+len(payload), 0, fragment, 64,
                       protocol, 0, 0xC0000201, 0xC6336402) + options + payload


def run(directory, frames):
    p = directory / "synthetic.pcap"
    with p.open("wb") as out:
        out.write(struct.pack("<IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, 65535, 1))
        for frame in frames:
            out.write(struct.pack("<IIII", 1, 0, len(frame), len(frame)))
            out.write(frame)
    return subprocess.check_output([sys.argv[1], str(p)], text=True, timeout=10)


if __name__ == "__main__":
    valid = eth + ip(udp)
    frames = [
        valid, eth + ip(udp, options=bytes(4)),
        eth + ip(struct.pack("!4H", 1112, 2222, 8, 0)),
        eth + ip(b"\x03\x03"+bytes(6)+ip(udp), protocol=1),
        eth + ip(udp, fragment=0x2000), eth + ip(udp, fragment=1),
        eth + ip(udp[:4]+b"\x00\x07\x00\x00"), valid[:-1], valid[:12],
        eth + b"\x4f" + ip(udp)[1:],
    ]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        assert run(directory, []) == "frames=0 udp=0 ignored=0 flows=0\n"
        for n in (1, 1000):
            output = run(directory, frames*n)
            assert output == (f"frames={10*n} udp={3*n} ignored={7*n} flows=2\n"
                              f"packets={2*n}\npackets={n}\n"), output
            print(output, end="")
