"""Debug script to check Azure OpenAI configuration."""
import os
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

print("=== Azure OpenAI Configuration ===\n")

endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
api_key = os.getenv("AZURE_OPENAI_API_KEY")
deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
api_version = os.getenv("AZURE_OPENAI_API_VERSION")

print(f"AZURE_OPENAI_ENDPOINT: {endpoint}")
print(f"AZURE_OPENAI_API_KEY: {'*' * 10 + api_key[-4:] if api_key else 'NOT SET'}")
print(f"AZURE_OPENAI_DEPLOYMENT: {deployment}")
print(f"AZURE_OPENAI_API_VERSION: {api_version}")

# Check if endpoint looks correct
if endpoint:
    if "/openai/deployments/" in endpoint:
        print("\n⚠️  WARNING: Your endpoint contains '/openai/deployments/' path!")
        print("   The endpoint should be just: https://your-resource.openai.azure.com/")
        print("   The SDK automatically adds the deployment path.")
    elif not endpoint.endswith("/"):
        print(f"\n⚠️  TIP: Consider adding trailing slash: {endpoint}/")

print("\n=== Testing Connection ===\n")

try:
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version or "2024-02-15-preview"
    )
    
    print(f"Testing with deployment: {deployment}")
    response = client.chat.completions.create(
        model=deployment,
        messages=[{"role": "user", "content": "Say 'hello' in one word"}],
        max_tokens=10
    )
    print(f"✅ SUCCESS! Response: {response.choices[0].message.content}")
except Exception as e:
    print(f"❌ ERROR: {e}")
    print("\nPossible fixes:")
    print("1. Check that AZURE_OPENAI_ENDPOINT is just the base URL (no /openai/deployments/...)")
    print("2. Verify AZURE_OPENAI_DEPLOYMENT matches exactly a deployment in Azure Portal")
    print("3. Confirm your API key is correct and has access to this deployment")
