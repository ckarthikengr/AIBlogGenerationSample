from src.states.blogstate import BlogState
from langchain_core.messages import SystemMessage,HumanMessage
from src.states.blogstate import Blog


  
class BlogNode:
    """
    A class to represent the blog node
    """

    def __init__(self,llm):
        self.llm=llm
    
    def title_creation(self,state:BlogState):
        """
        create the title for the blog
        """
        if "topic" in state and state["topic"]:
            prompt="""
                    You are an expert blog content writer. Use Markdown formattings. 
                    Generate a blog title for the {topic}. This title should be creative 
                    and SEO friendly and one liner.
                    """
            system_message=prompt.format(topic=state["topic"])
            response=self.llm.invoke(system_message)
            return {"blog":{"title":response.content}}
        
    def content_generation(self,state:BlogState):
        if "topic" in state and state["topic"]:
            system_prompt="""
                You are expert blog writer. Use Markdown formatting.
                Generate a detailed blog content with detailed breakdown for the {topic}
                """
            system_message= system_prompt.format(topic=
                                                 state["topic"])
            response = self.llm.invoke(system_message)
            return {"blog":{"title": state['blog']['title'], "content": response.content}}
    
    def translation(self,state:BlogState):
        """ 
        Translate the blog content to the desired language
        """

        translation_prompt="""
            You are an expert translator. Translate the following blog content to {language} language while keeping
            the original meaning intact and also keeping the markdown formatting intact.
            - Maintain the original tone, style, and formatting of the blog post.
            - Adapt cultural references and idiomatic expressions to resonate with the target audience for the {language} language.

            Original Blog Content:
            {blog_content}
            """
        
        blog_content=state["blog"]["content"]
        messages=[
            HumanMessage(content=translation_prompt.format(language=state["current_language"],blog_content=blog_content))
        ]
        translation_content = self.llm.with_structured_output(Blog).invoke(messages)
        return {"blog": {"content": translation_content}}

    def route(self,state:BlogState):
        return {"current_language":state['current_language']}
    
    def route_decision(self, state:BlogState):
        """
        Route the content to the respective translation function.
        """
        if state["current_language"]=="hindi":
            return "hindi"
        elif state["current_language"]=="french":
            return "french"
        else:
            return state["current_language"]
