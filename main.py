from crew import LitReviewCrew
import os
from dotenv import load_dotenv

# Load environment variables (e.g., GOOGLE_API_KEY)
load_dotenv()

def run():
    # Check for necessary API keys for Gemini and Serper
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY not found.")
        print("Please set it in your .env file or as an environment variable.")
        return
    
    if not os.getenv("SERPER_API_KEY"):
        print("Error: SERPER_API_KEY not found.")
        print("Please set it in your .env file or as an environment variable.")
        return

    topic = "Deepfake Audio Detection Techniques"
    crew_instance = LitReviewCrew(topic)
    
    crew = crew_instance.setup_crew()
    
    print(f"🚀 Starting Crew to generate literature review for: '{topic}'")
    print("="*60)
    
    # Kick off the crew
    # The result will be the output of the final task
    result = crew.kickoff()
    
    print("\n" + "="*60)
    print("✅ Crew run finished.")
    print("\nFinal Result:")
    print(result)
    print(f"\nCheck the 'output/final_report.md' file for the structured report.")

if __name__ == "__main__":
    run()