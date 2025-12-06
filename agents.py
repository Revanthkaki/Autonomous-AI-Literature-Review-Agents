from crewai import Agent
from crewai_tools import SerperDevTool
from tools.report_tool import ReportWriteTool

# TOOLS  integration
search_tool = SerperDevTool()
write_tool = ReportWriteTool()

# PROMPT DESIGN

class LitReviewAgents:
    """Class to define all agents for the literature review crew."""

    def planner(self, llm):
        return Agent(
            role="Research Planner",
            goal="Define a clear, structured plan and key sub-topics for a literature review on {topic}.",
            backstory=(
                "You are an expert academic planner. You meticulously "
                "deconstruct complex topics into logical sections and "
                "identify the most relevant, distinct sub-topics for focused research."
            ),
            allow_delegation=False,
            verbose=True,
            llm=llm
        )

    def researcher_signal(self, llm):
        return Agent(
            role="Signal Processing Research Specialist",
            goal="Find recent, high-quality papers and articles on 'Signal Processing and Acoustic Feature-based' methods for deepfake audio detection.",
            backstory=(
                "You are a researcher specializing in digital signal processing (DSP) and "
                "acoustics. You know exactly where to find papers on features like "
                "MFCCs, LFCCs, and spectral analysis for audio forensics."
            ),
            tools=[search_tool],
            allow_delegation=False,
            verbose=True,
            llm=llm
        )

    def researcher_dl(self, llm):
        return Agent(
            role="Deep Learning Research Specialist",
            goal="Find recent, high-quality papers and articles on 'Deep Learning and Spectrogram-based' methods for deepfake audio detection.",
            backstory=(
                "You are a deep learning expert with a focus on audio and computer vision. "
                "You are adept at finding state-of-the-art research on "
                "CNNs, RNNs, and Transformers applied to audio spectrograms for classification."
            ),
            tools=[search_tool],
            allow_delegation=False,
            verbose=True,
            llm=llm
        )

    def synthesizer(self, llm):
        return Agent(
            role="Lead Synthesizer",
            goal="Draft a coherent, comprehensive literature review draft by synthesizing the research findings from all specialists.",
            backstory=(
                "You are a skilled academic writer. Your strength lies in "
                "taking complex, separate pieces of research and weaving them into a "
                "single, easy-to-read narrative, following the structure set by the Planner."
            ),
            allow_delegation=False,
            verbose=True,
            llm=llm
        )

    def critic(self, llm):
        return Agent(
            role="Critical Reviewer",
            goal="Critically review the draft for logical flow, technical accuracy, clarity, and any missing research gaps.",
            backstory=(
                "You are a seasoned professor known for your sharp eye. "
                "You provide clear, actionable feedback to elevate a draft from good to great. "
                "You must identify at least 3 specific points for improvement."
            ),
            allow_delegation=False,
            verbose=True,
            llm=llm
        )

    def format_validator(self, llm):
        return Agent(
            role="Final Report Validator and Formatter",
            goal=(
                "Incorporate the critic's feedback into the final draft, "
                "ensure the entire report is perfectly formatted in Markdown, "
                "and use the ReportWriteTool to save the final file."
            ),
            backstory=(
                "You are a meticulous editor with a passion for structure. "
                "You are responsible for the final polish. You ensure all sections are "
                "correct, the markdown is clean, and the final file is saved correctly using the provided tool."
            ),
            tools=[write_tool],
            allow_delegation=False,
            verbose=True,
            llm=llm
        )