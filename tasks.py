from crewai import Task

class LitReviewTasks:
    """Class to define all tasks for the crew."""

    def plan_task(self, agent, topic):
        return Task(
            description=(
                f"Create a detailed plan for a literature review on '{topic}'. "
                "The plan must include: "
                "1. A brief introduction section. "
                "2. Two distinct sub-topic sections: "
                "   - 'Signal Processing and Acoustic Feature-based Methods' "
                "   - 'Deep Learning and Spectrogram-based Methods' "
                "3. A section on 'Identified Research Gaps'. "
                "4. A brief conclusion section."
            ),
            expected_output=(
                "A structured JSON object outlining the report sections "
                "and providing a clear description for each research sub-topic."
            ),
            agent=agent,
        )

    def research_signal_task(self, agent, context):
        return Task(
            description=(
                "Based on the planner's guide, conduct research on 'Signal Processing "
                "and Acoustic Feature-based Methods' for deepfake audio detection. "
                "Find at least 3-5 key papers, techniques (e.g., MFCCs, ASVspoof datasets), "
                "and summarize their findings."
            ),
            expected_output=(
                "A detailed summary report of findings, including key techniques, "
                "paper titles, and their conclusions. Format as clean text."
            ),
            agent=agent,
            context=context,
        )

    def research_dl_task(self, agent, context):
        return Task(
            description=(
                "Based on the planner's guide, conduct research on 'Deep Learning "
                "and Spectrogram-based Methods' for deepfake audio detection. "
                "Find at least 3-5 key papers, models (e.g., CNNs, ResNet, LCNN), "
                "and summarize their findings."
            ),
            expected_output=(
                "A detailed summary report of findings, including key models, "
                "paper titles, and their performance/conclusions. Format as clean text."
            ),
            agent=agent,
            context=context,
        )

    def synthesize_task(self, agent, context):
        return Task(
            description=(
                "Synthesize the research findings from both the Signal Processing and "
                "Deep Learning specialists. You must follow the exact structure "
                "provided by the Planner. Combine the findings into a single, "
                "coherent draft of the literature review."
            ),
            expected_output=(
                "A complete, well-written literature review draft in Markdown format, "
                "including all sections from the plan."
            ),
            agent=agent,
            context=context,
        )

    def critique_task(self, agent, context):
        return Task(
            description=(
                "Critically review the synthesized draft. Check for: "
                "1. Logical flow and smooth transitions between sections. "
                "2. Technical accuracy of the summaries. "
                "3. Clarity and readability. "
                "4. Any obvious gaps or biases. "
                "Provide a bulleted list of 3-5 actionable feedback points."
            ),
            expected_output=(
                "A concise list of 3-5 actionable improvement points for the draft."
            ),
            agent=agent,
            context=context,
        )

    def final_format_task(self, agent, context):
        return Task(
            description=(
                "Take the original draft and the critic's feedback. "
                "1. Incorporate all feedback points to improve the draft. "
                "2. Ensure the *entire* document is perfectly formatted as a "
                "single Markdown file. "
                "3. Use the `ReportWriteTool` to save this final, polished "
                "Markdown string to a file. The content passed to the tool "
                "must be the full report."
            ),
            expected_output=(
                "The final confirmation message from the ReportWriteTool, "
                "e.g., 'Successfully wrote the report to output/final_report.md'."
            ),
            agent=agent,
            context=context,
        )