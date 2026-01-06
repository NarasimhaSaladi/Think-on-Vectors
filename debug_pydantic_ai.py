"""Debug script to test the updated Azure OpenAI configuration."""
import asyncio
from dotenv import load_dotenv

load_dotenv()

print("=== Testing Updated Azure OpenAI with pydantic-ai ===\n")

# Test using our updated providers
from src.providers import get_llm_model

try:
    model = get_llm_model()
    print(f"✅ Model created successfully: {type(model).__name__}")
    print(f"   Model name: {model.model_name}")
    
    # Test with a simple agent call
    from pydantic_ai import Agent
    
    agent = Agent(model)
    
    async def test():
        result = await agent.run("Say 'hello' in one word")
        return result.output
    
    response = asyncio.run(test())
    print(f"✅ Response: {response}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
