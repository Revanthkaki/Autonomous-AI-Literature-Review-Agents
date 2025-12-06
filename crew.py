from crewai import Crew, Process
from agents import LitReviewAgents
from tasks import LitReviewTasks
from crewai.llm import LLM  # Import this
import os

class LitReviewCrew:
    def __init__(self, topic):
        self.topic = topic
        self.agents = LitReviewAgents()
        self.tasks = LitReviewTasks()

    def setup_crew(self):
        # --- THIS IS THE UPDATED LLM SETUP ---
        llm = LLM(
            # THIS IS THE FIX:
            # We are changing "gemini/gemini-1.5-pro-latest" to "gemini/gemini-pro"
            model="gemini/gemini-2.5-flash",
            config={
                "api_key": os.getenv("GOOGLE_API_KEY")
            }
        )
        
        # 1. Define Agents (and pass the LLM)
        # (This part is unchanged)
        planner = self.agents.planner(llm=llm)
        researcher_signal = self.agents.researcher_signal(llm=llm)
        researcher_dl = self.agents.researcher_dl(llm=llm)
        synthesizer = self.agents.synthesizer(llm=llm)
        critic = self.agents.critic(llm=llm)
        validator = self.agents.format_validator(llm=llm)

        # 2. Define Tasks
        # CONTEXT SHARING 

        plan_task = self.tasks.plan_task(planner, self.topic)
        research_signal_task = self.tasks.research_signal_task(
            researcher_signal, [plan_task]
        )
        research_dl_task = self.tasks.research_dl_task(
            researcher_dl, [plan_task]
        )
        synthesize_task = self.tasks.synthesize_task(
            synthesizer, [research_signal_task, research_dl_task]
        )
        critique_task = self.tasks.critique_task(
            critic, [synthesize_task]
        )
        final_format_task = self.tasks.final_format_task(
            validator, [synthesize_task, critique_task]
        )

        # 3. Assemble Crew
        # (This part is unchanged)
        return Crew(
            agents=[
                planner, 
                researcher_signal, 
                researcher_dl, 
                synthesizer, 
                critic, 
                validator
            ],
            tasks=[
                plan_task, 
                research_signal_task, 
                research_dl_task, 
                synthesize_task, 
                critique_task, 
                final_format_task
            ],
            process=Process.sequential,
            verbose=True,
            memory=True,
            llm=llm
        )