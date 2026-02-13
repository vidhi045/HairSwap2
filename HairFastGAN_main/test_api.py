import requests
import subprocess
import time
import os
import sys

def test_api():
    print("Starting API server...")
    # Start the API server in the background
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    try:
        # Wait for server to start
        print("Waiting for server to start (60s)...")
        time.sleep(60)  # Give it ample time to load the model

        url = "http://127.0.0.1:8000/generate"
        files = {
            'source': open('input/0.png', 'rb'),
            'target': open('input/1.png', 'rb'),
            'hair_color': open('input/2.png', 'rb')
        }
        
        print("Sending request to /generate...")
        start_time = time.time()
        response = requests.post(url, files=files)
        end_time = time.time()
        
        print(f"Response status: {response.status_code}")
        print(f"Time taken: {end_time - start_time:.2f}s")
        
        if response.status_code == 200:
            data = response.json()
            print("Response JSON:", data)
            if data.get("success") and data.get("output_url"):
                print("TEST PASSED: Output URL received.")
            else:
                print("TEST FAILED: Missing success or output_url.")
            
            # Print output_url content to verify
            # output_url = data.get("output_url")
            # print(f"Output URL: {output_url}")
        else:
            print(f"TEST FAILED: Server returned {response.status_code}")
            print(response.text)

    except Exception as e:
        print(f"TEST FAILED with exception: {e}")
    finally:
        print("Terminating server...")
        process.terminate()
        try:
            outs, errs = process.communicate(timeout=10)
            print("Server output:", outs.decode('utf-8', errors='ignore'))
            print("Server error:", errs.decode('utf-8', errors='ignore'))
        except Exception as e:
            print(f"Error reading server output: {e}")
            process.kill()

if __name__ == "__main__":
    if not os.path.exists("input/0.png") or not os.path.exists("input/1.png") or not os.path.exists("input/2.png"):
        print("Skipping test: Input images not found in input/ directory.")
    else:
        test_api()
