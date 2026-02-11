# Main Functions

The `main()` function orchestrates the following workflow:

1. **Upload Audio Files** - Uploads all WAV files from `AUDIO_FILES_DIR` to GCS asynchronously
2. **Create Batch Input** - Generates a JSONL file with all audio file requests and uploads to GCS
3. **Submit Batch Job** - Creates and submits a batch prediction job to Vertex AI
4. **Wait for Completion** - Monitors the job until it completes successfully
5. **Download Results** - Retrieves processed results from GCS
6. **Parse and Analyze** - Converts results to DataFrame with cost calculations
7. **Save Results** - Exports results to CSV file in the output directory

## Helper Functions

### `calculate_cost(input_tokens, output_tokens, model_name)`
Calculates the cost in USD based on token usage and model pricing.
- **Parameters:**
  - `input_tokens`: Number of input tokens consumed
  - `output_tokens`: Number of output tokens generated
  - `model_name`: Name of the Gemini model used
- **Returns:** Tuple of (input_cost, output_cost, total_cost) in USD

### `upload_single_file(bucket, filename, local_dir, bucket_name, executor)`
Uploads a single audio file to Google Cloud Storage asynchronously.
- **Returns:** Dictionary with file metadata (filename, GCS URI, size, etc.)

### `upload_audio_files_to_gcs(local_dir, bucket_name)`
Uploads all WAV files from a local directory to GCS asynchronously using parallel processing.
- **Returns:** List of uploaded file metadata dictionaries

### `create_batch_input_jsonl(uploaded_files, bucket_name, prompt)`
Creates a JSONL file formatted for Vertex AI batch prediction jobs.
- **Parameters:**
  - `uploaded_files`: List of uploaded file metadata
  - `bucket_name`: GCS bucket name
  - `prompt`: Analysis prompt to use for each audio file
- **Returns:** GCS URI of the created JSONL file

### `submit_batch_job(input_uri, output_prefix, model_name)`
Submits a batch prediction job to Vertex AI.
- **Parameters:**
  - `input_uri`: GCS URI of the input JSONL file
  - `output_prefix`: GCS prefix for output files
  - `model_name`: Gemini model to use
- **Returns:** BatchPredictionJob object

### `download_and_parse_results(output_prefix, bucket_name)`
Downloads batch processing results from GCS and parses JSONL output.
- **Returns:** List of parsed result dictionaries

### `parse_results_to_dataframe(results, uploaded_files, model_name, latency_seconds)`
Converts results into a pandas DataFrame with cost analysis and summary row.
- **Returns:** DataFrame with columns: file_name, file_size_mb, gcs_uri, model_used, input_tokens, output_tokens, total_tokens, input_cost_usd, output_cost_usd, total_cost_usd, response_text

### `save_results(df, output_dir)`
Saves the results DataFrame to a CSV file with timestamp.
- **Returns:** Path to the saved CSV file


## Environment Variables

Create a `.env` file in the project root with the following variables:

```
PROJECT_ID=your-gcp-project-id
LOCATION=us-central1
BUCKET_NAME=your-gcs-bucket-name
MODEL_NAME=gemini-2.0-flash-exp
AUDIO_FILES_DIR=./audio_files
OUTPUT_DIR=./output
ANALYSIS_PROMPT=Transcribe this audio and provide a brief summary of the content, key topics discussed, and speaker sentiment.
```

## Installation

1. using uv:
```bash
uv sync
```

2. Set up Google Cloud authentication:
```bash
gcloud auth application-default login
```