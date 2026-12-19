"""
@file gameplay/generate_assets.py
@brief Downloads standard Wikimedia chess SVGs with retry logic and backoff for HTTP 429.
"""

import os
import time
import urllib.error
import urllib.request

PIECE_URLS = {
    "white_pawn": "https://upload.wikimedia.org/wikipedia/commons/4/45/Chess_plt45.svg",
    "white_knight": "https://upload.wikimedia.org/wikipedia/commons/7/70/Chess_nlt45.svg",
    "white_bishop": "https://upload.wikimedia.org/wikipedia/commons/b/b1/Chess_blt45.svg",
    "white_rook": "https://upload.wikimedia.org/wikipedia/commons/7/72/Chess_rlt45.svg",
    "white_queen": "https://upload.wikimedia.org/wikipedia/commons/1/15/Chess_qlt45.svg",
    "white_king": "https://upload.wikimedia.org/wikipedia/commons/4/42/Chess_klt45.svg",
    "black_pawn": "https://upload.wikimedia.org/wikipedia/commons/c/c7/Chess_pdt45.svg",
    "black_knight": "https://upload.wikimedia.org/wikipedia/commons/e/ef/Chess_ndt45.svg",
    "black_bishop": "https://upload.wikimedia.org/wikipedia/commons/9/98/Chess_bdt45.svg",
    "black_rook": "https://upload.wikimedia.org/wikipedia/commons/f/ff/Chess_rdt45.svg",
    "black_queen": "https://upload.wikimedia.org/wikipedia/commons/4/47/Chess_qdt45.svg",
    "black_king": "https://upload.wikimedia.org/wikipedia/commons/f/f0/Chess_kdt45.svg",
}

NUMERIC_MAPPING = {
    "1": "white_pawn",
    "2": "white_knight",
    "3": "white_bishop",
    "4": "white_rook",
    "5": "white_queen",
    "6": "white_king",
    "-1": "black_pawn",
    "-2": "black_knight",
    "-3": "black_bishop",
    "-4": "black_rook",
    "-5": "black_queen",
    "-6": "black_king",
}

# Wikimedia strictly requires a specific, descriptive User-Agent with contact info
HEADERS = {
    "User-Agent": "ChessGameClient/1.0 (https://github.com/my-chess-app; contact: chess-dev@localdomain.test)"
}


def download_file_with_retry(
    url: str, dest_path: str, max_retries: int = 5, backoff: float = 3.0
):
    # Skip if file was already successfully downloaded
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 200:
        with open(dest_path, "rb") as f:
            return f.read(), True

    req = urllib.request.Request(url, headers=HEADERS)

    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req) as resp:
                data = resp.read()
            with open(dest_path, "wb") as f:
                f.write(data)
            return data, False
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait_time = backoff * (2 ** (attempt - 1))
                print(
                    f"[HTTP 429] Rate-limited on {url}. Retrying in {wait_time:.1f}s (attempt {attempt}/{max_retries})..."
                )
                time.sleep(wait_time)
            else:
                raise e
        except Exception as e:
            print(f"Connection error: {e}. Retrying...")
            time.sleep(backoff)

    raise RuntimeError(
        f"Failed to download {url} after {max_retries} retries due to rate limiting."
    )


def download_pieces(
    output_dir: str = "/app/assets/pieces", save_numeric_names: bool = True
):
    os.makedirs(output_dir, exist_ok=True)

    for name, url in PIECE_URLS.items():
        named_path = os.path.join(output_dir, f"{name}.svg")

        try:
            data, skipped = download_file_with_retry(url, named_path)
            if skipped:
                print(f"Skipped existing: {name}.svg ({len(data)} bytes)")
            else:
                print(f"Downloaded: {name}.svg ({len(data)} bytes)")
                # Delay between requests to remain under the threshold
                time.sleep(1.5)

            if save_numeric_names:
                for num_key, mapped_name in NUMERIC_MAPPING.items():
                    if mapped_name == name:
                        num_path = os.path.join(output_dir, f"{num_key}.svg")
                        with open(num_path, "wb") as nf:
                            nf.write(data)

        except Exception as err:
            print(f"Error for {name}: {err}")

    print(f"\nAll pieces are in: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    download_pieces()