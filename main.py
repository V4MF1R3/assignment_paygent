"""
The main() function orchestrates the following workflow:

1. Upload Audio Files - Uploads all WAV files from AUDIO_FILES_DIR to GCS asynchronously
2. Create Batch Input - Generates a JSONL file with all audio file requests and uploads to GCS
3. Submit Batch Job - Creates and submits a batch prediction job to Vertex AI
4. Wait for Completion - Monitors the job until it completes successfully
5. Download Results - Retrieves processed results from GCS
6. Parse and Analyze - Converts results to DataFrame with cost calculations
7. Save Results - Exports results to CSV file in the output directory
"""

import os
import json
import time
import asyncio
import logging
import pandas as pd
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from google.cloud import storage
from google.cloud import aiplatform
from google.cloud.aiplatform import BatchPredictionJob
from google.cloud.aiplatform_v1.types import JobState
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

PROJECT_ID = os.getenv('PROJECT_ID')
LOCATION = os.getenv('LOCATION', 'us-central1')
BUCKET_NAME = os.getenv('BUCKET_NAME')
MODEL_NAME = os.getenv('MODEL_NAME')
AUDIO_FILES_DIR = os.getenv('AUDIO_FILES_DIR', './audio_files')
OUTPUT_DIR = os.getenv('OUTPUT_DIR', './output')
ANALYSIS_PROMPT = os.getenv('ANALYSIS_PROMPT', 
    'Transcribe this audio and provide a brief summary of the content, key topics discussed, and speaker sentiment.')

PRICING = {
    "gemini-2.0-flash-exp": {
        "input": 0.075,
        "output": 0.30
    },
    "gemini-2.0-flash-thinking-exp": {
        "input": 0.075,
        "output": 0.30
    },
    "gemini-1.5-flash": {
        "input": 0.075,
        "output": 0.30
    },
    "gemini-1.5-flash-8b": {
        "input": 0.0375,
        "output": 0.15
    },
    "gemini-1.5-pro": {
        "input": 1.25,
        "output": 5.00
    },
    "gemini-1.5-pro-latest": {
        "input": 1.25,
        "output": 5.00
    },
    "gemini-2.5-flash": {
        "input": 0.075,
        "output": 0.30
    },
    "gemini-2.5-pro": {
        "input": 1.25,
        "output": 5.00
    }
}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_cost(input_tokens, output_tokens, model_name):
    """
    Calculate cost based on token usage and model pricing.
    
    Args:
        input_tokens: Number of input tokens
        output_tokens: Number of output tokens
        model_name: Name of the model used
    
    Returns:
        tuple: (input_cost, output_cost, total_cost) in USD
    """
    # Get pricing for the model, default to gemini-1.5-flash if not found
    pricing = PRICING.get(model_name)
    
    # Calculate costs (pricing is per 1M tokens)
    input_cost = (input_tokens / 1_000_000) * pricing['input']
    output_cost = (output_tokens / 1_000_000) * pricing['output']
    total_cost = input_cost + output_cost
    
    return input_cost, output_cost, total_cost


async def upload_single_file(bucket, filename, local_dir, bucket_name, executor):
    """Upload a single file to GCS asynchronously"""
    local_path = os.path.join(local_dir, filename)
    gcs_path = f"audio-inputs/{filename}"
    await asyncio.get_event_loop().run_in_executor(
        executor, bucket.blob(gcs_path).upload_from_filename, local_path
    )
    
    file_size = round(os.path.getsize(local_path) / (1024 * 1024), 2)
    gcs_uri = f"gs://{bucket_name}/{gcs_path}"
    
    logger.info(f"✓ Uploaded: {filename} ({file_size} MB)")
    
    return {
        'filename': filename,
        'local_path': local_path,
        'gcs_uri': gcs_uri,
        'mime_type': 'audio/wav',
        'size_mb': file_size
    }


async def upload_audio_files_to_gcs(local_dir, bucket_name):
    """Upload all WAV files from local directory to GCS asynchronously"""
    if not os.path.exists(local_dir):
        raise FileNotFoundError(f"Directory '{local_dir}' not found")
    
    audio_files = [f for f in os.listdir(local_dir)
                   if os.path.isfile(os.path.join(local_dir, f)) and f.lower().endswith('.wav')]
    
    bucket = storage.Client(project=PROJECT_ID).bucket(bucket_name)
    logger.info(f"📤 Uploading {len(audio_files)} WAV files from '{local_dir}'...")
    
    with ThreadPoolExecutor(max_workers=min(len(audio_files), 10)) as executor:
        uploaded_files = await asyncio.gather(*[
            upload_single_file(bucket, f, local_dir, bucket_name, executor) for f in audio_files
        ])
    
    logger.info(f"✓ Upload completed: {len(uploaded_files)} files")
    return uploaded_files


def create_batch_input_jsonl(uploaded_files, bucket_name, prompt):
    """Create JSONL file for batch processing"""
    storage_client = storage.Client(project=PROJECT_ID)
    bucket = storage_client.bucket(bucket_name)
    
    jsonl_lines = []
    
    for file_info in uploaded_files:
        request = {
            "request": {
                "contents": [{
                    "role": "user",
                    "parts": [
                        {
                            "fileData": {
                                "mimeType": file_info['mime_type'],
                                "fileUri": file_info['gcs_uri']
                            }
                        },
                        {
                            "text": prompt
                        }
                    ]
                }]
            }
        }
        jsonl_lines.append(json.dumps(request))
    
    jsonl_content = '\n'.join(jsonl_lines)
    
    # Upload JSONL to GCS
    jsonl_blob = bucket.blob("batch-inputs/batch_input.jsonl")
    jsonl_blob.upload_from_string(jsonl_content)
    
    jsonl_uri = f"gs://{bucket_name}/batch-inputs/batch_input.jsonl"
    logger.info(f"✓ Batch input JSONL created: {jsonl_uri} ({len(jsonl_lines)} requests)")
    
    return jsonl_uri


def submit_batch_job(input_uri, output_prefix, model_name):
    """Submit batch prediction job to Vertex AI"""
    if not LOCATION:
        raise ValueError("LOCATION cannot be empty. Please set a valid region in .env file")
    
    aiplatform.init(project=PROJECT_ID, location=LOCATION)
    
    model_resource = f"projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{model_name}"
    
    batch_job = BatchPredictionJob.create(
        job_display_name=f"audio-batch-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        model_name=model_resource,
        gcs_source=[input_uri],
        gcs_destination_prefix=output_prefix,
        instances_format="jsonl",
        predictions_format="jsonl"
    )
    
    logger.info(f"🚀 Batch job created: {batch_job.display_name}")
    logger.info(f"   Model: {model_name} | Location: {LOCATION}")
    
    return batch_job


def download_and_parse_results(output_prefix, bucket_name):
    """Download and parse batch processing results"""
    prefix = output_prefix.replace(f"gs://{bucket_name}/", "")
    
    bucket = storage.Client(project=PROJECT_ID).bucket(bucket_name)
    blobs = [b for b in bucket.list_blobs(prefix=prefix) if b.name.endswith('.jsonl')]
    
    if not blobs:
        raise Exception(f"No output files found at {output_prefix}")
    
    logger.info(f"📥 Downloading results from {output_prefix}...")
    
    results = []
    for blob in blobs:
        for line in blob.download_as_text().strip().split('\n'):
            if line.strip():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.warning(f"⚠️  Could not parse line from {blob.name}")
    
    logger.info(f"✓ Downloaded {len(results)} results")
    return results


def parse_results_to_dataframe(results, uploaded_files, model_name, latency_seconds):
    """Parse results and create detailed dataframe"""
    # Create a mapping from GCS URI to file info for efficient lookup
    file_info_map = {file_info['gcs_uri']: file_info for file_info in uploaded_files}
    
    parsed_data = []
    
    for result in results:
        # Extract file URI from the result's request
        try:
            request = result.get('request', {})
            contents = request.get('contents', [{}])
            parts = contents[0].get('parts', [])
            
            # Find the fileData part to get the file URI
            file_uri = None
            for part in parts:
                if 'fileData' in part and part['fileData'] and 'fileUri' in part['fileData']:
                    file_uri = part['fileData']['fileUri']
                    break
            
            if not file_uri:
                logger.warning(f"⚠️  Could not find file URI in result, skipping...")
                continue
            
            # Match result to file info by URI
            file_info = file_info_map.get(file_uri)
            if not file_info:
                logger.warning(f"⚠️  No matching file info found for URI: {file_uri}, skipping...")
                continue
            
        except (KeyError, IndexError) as e:
            logger.warning(f"⚠️  Error extracting file URI from result: {str(e)}, skipping...")
            continue
        
        # Parse response data
        try:
            response = result['response']
            candidate = response['candidates'][0]
            usage = response['usageMetadata']
            
            response_text = candidate['content']['parts'][0].get('text', '')
            
            input_tokens = usage['promptTokenCount']
            output_tokens = usage['candidatesTokenCount']
            total_tokens = usage['totalTokenCount']
            
            input_cost, output_cost, total_cost = calculate_cost(input_tokens, output_tokens, model_name)
            
            parsed_data.append({
                'file_name': file_info['filename'],
                'file_size_mb': file_info['size_mb'],
                'gcs_uri': file_info['gcs_uri'],
                'model_used': model_name,
                'input_tokens': input_tokens,
                'output_tokens': output_tokens,
                'total_tokens': total_tokens,
                'input_cost_usd': round(input_cost, 6),
                'output_cost_usd': round(output_cost, 6),
                'total_cost_usd': round(total_cost, 6),
                'response_text': response_text
            })
        except (KeyError, IndexError) as e:
            logger.warning(f"⚠️  Error parsing response for file {file_info.get('filename', 'unknown')}: {str(e)}, skipping...")
            continue
    
    if not parsed_data:
        logger.error("❌ No valid results to parse. Cannot create dataframe.")
        raise ValueError("No valid results found after parsing")
    
    df = pd.DataFrame(parsed_data)
    
    # Create summary row
    summary = {
        'file_name': 'TOTAL',
        'file_size_mb': df['file_size_mb'].sum(),
        'gcs_uri': '',
        'model_used': model_name,
        'input_tokens': df['input_tokens'].sum(),
        'output_tokens': df['output_tokens'].sum(),
        'total_tokens': df['total_tokens'].sum(),
        'input_cost_usd': df['input_cost_usd'].sum(),
        'output_cost_usd': df['output_cost_usd'].sum(),
        'total_cost_usd': df['total_cost_usd'].sum(),
        'response_text': ''
    }
    
    df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
    
    return df


def save_results(df, output_dir='./output'):
    """Save results to CSV file"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    csv_path = os.path.join(output_dir, f'batch_results_{timestamp}.csv')
    df.to_csv(csv_path, index=False)
    

    
    return csv_path


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    try:
        logger.info("="*70)
        logger.info("VERTEX AI BATCH AUDIO PROCESSING")
        logger.info("="*70)
        logger.info(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Project: {PROJECT_ID} | Location: {LOCATION} | Model: {MODEL_NAME}")
        
        # Step 1: Upload WAV audio files to GCS (async)
        uploaded_files = asyncio.run(upload_audio_files_to_gcs(AUDIO_FILES_DIR, BUCKET_NAME))
        
        # Step 2: Create batch input JSONL file
        input_uri = create_batch_input_jsonl(uploaded_files, BUCKET_NAME, ANALYSIS_PROMPT)
        
        # Step 3: Submit batch prediction job to Vertex AI
        output_prefix = f"gs://{BUCKET_NAME}/batch-outputs/"
        batch_job = submit_batch_job(input_uri, output_prefix, MODEL_NAME)
        
        # Step 4: Wait for batch job to complete
        logger.info(f"⏳ Waiting for batch job '{batch_job.display_name}' to complete...")
        start_time = time.time()
        
        try:
            batch_job.wait_for_completion()
            latency_seconds = time.time() - start_time
            logger.info(f"✓ Job completed successfully in {latency_seconds:.1f}s ({latency_seconds/60:.1f} min)")
        except RuntimeError as e:
            elapsed = time.time() - start_time
            logger.error(f"❌ Job failed after {elapsed:.1f}s: {str(e)}")
            return
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"❌ Error monitoring job after {elapsed:.1f}s: {str(e)}")
            return
        
        # Step 5: Download and parse results from GCS
        results = download_and_parse_results(output_prefix, BUCKET_NAME)
        
        # Step 6: Parse results into dataframe with cost analysis
        df = parse_results_to_dataframe(results, uploaded_files, MODEL_NAME, latency_seconds)
        
        # Step 7: Save results to CSV
        csv_path = save_results(df, OUTPUT_DIR)
        
        logger.info(f"\n✅ Processing complete!")
        logger.info(f"📊 Results saved to: {csv_path}")
        
    except FileNotFoundError as e:
        logger.error(f"❌ Error: {str(e)}")
        logger.error(f"   Please ensure directory '{AUDIO_FILES_DIR}' exists with WAV files")
        
    except ValueError as e:
        logger.error(f"❌ Configuration Error: {str(e)}")
        logger.error("   Please check your .env file")
        
    except Exception as e:
        import traceback
        logger.error(f"❌ Error: {str(e)}")
        logger.debug(traceback.format_exc())


if __name__ == "__main__":
    main()