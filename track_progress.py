"""
Live progress tracker for indexing.
Run this to monitor indexing progress in real-time.
"""
import time
import os
from datetime import datetime

def track_progress():
    """Monitor indexing progress in real-time."""
    print("=" * 80)
    print("LIVE INDEXING PROGRESS TRACKER")
    print("=" * 80)
    print("\nPress Ctrl+C to stop monitoring\n")

    last_url = 0
    start_time = time.time()

    try:
        while True:
            if not os.path.exists('indexing.log'):
                print("Waiting for indexing.log to be created...")
                time.sleep(2)
                continue

            # Read log file
            with open('indexing.log', 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # Find latest URL number
            import re
            url_matches = re.findall(r'\[(\d+)/1560\]', content)
            if url_matches:
                current_url = int(url_matches[-1])
            else:
                current_url = 0

            # Find latest batch
            batch_matches = re.findall(r'Batch (\d+)/312', content)
            if batch_matches:
                current_batch = int(batch_matches[-1])
            else:
                current_batch = 0

            # Count chunks
            chunk_matches = re.findall(r'OK Batch \d+: \d+ docs -> (\d+) chunks', content)
            total_chunks = sum(int(c) for c in chunk_matches)

            # Calculate stats
            percent_complete = (current_url / 1560) * 100
            urls_remaining = 1560 - current_url
            elapsed_time = time.time() - start_time

            if current_url > last_url and elapsed_time > 0:
                rate = (current_url - last_url) / (elapsed_time / 60)  # URLs per minute
                if rate > 0:
                    eta_minutes = urls_remaining / rate
                else:
                    eta_minutes = 0
            else:
                rate = 0
                eta_minutes = 0

            # Clear screen and display
            os.system('cls' if os.name == 'nt' else 'clear')

            print("=" * 80)
            print("LIVE INDEXING PROGRESS TRACKER")
            print("=" * 80)
            print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print()

            # Progress bar
            bar_length = 50
            filled = int(bar_length * current_url / 1560)
            bar = '█' * filled + '░' * (bar_length - filled)
            print(f"Progress: [{bar}] {percent_complete:.1f}%")
            print()

            # Stats
            print(f"URLs Processed:    {current_url:,} / 1,560")
            print(f"Batch:             {current_batch} / 312")
            print(f"Chunks Created:    {total_chunks:,}")
            print()
            print(f"Speed:             {rate:.1f} URLs/min")
            print(f"Remaining:         {urls_remaining:,} URLs")
            print(f"ETA:               {eta_minutes:.0f} minutes")
            print()

            # Check if complete
            if "Index created successfully" in content:
                print("✅ INDEXING COMPLETE!")
                print()
                final_match = re.search(r'OK Total chunks: (\d+)', content)
                if final_match:
                    print(f"Final chunk count: {final_match.group(1)}")
                break

            print("Press Ctrl+C to stop monitoring")
            print("=" * 80)

            # Update for next iteration
            last_url = current_url
            start_time = time.time()

            # Wait before next update
            time.sleep(5)

    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user.")
    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    track_progress()
