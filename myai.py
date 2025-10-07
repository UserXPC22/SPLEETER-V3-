import openai
import os
from datetime import datetime

class MyAI:
    def __init__(self):
        # Set your OpenAI API key here
        # You can get this from https://platform.openai.com/api-keys
        self.api_key = "your-api-key-here"
        openai.api_key = self.api_key
        
        self.conversation_history = []
        
    def chat(self, user_input):
        try:
            # Add user message to history
            self.conversation_history.append({"role": "user", "content": user_input})
            
            # Call OpenAI API
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",  # or "gpt-4" if you have access
                messages=self.conversation_history,
                max_tokens=150,
                temperature=0.7
            )
            
            # Get the AI's response
            ai_response = response.choices[0].message.content.strip()
            
            # Add AI response to history
            self.conversation_history.append({"role": "assistant", "content": ai_response})
            
            return ai_response
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def clear_history(self):
        self.conversation_history = []
        print("🧠 Memory cleared!")

def print_header():
    print("=" * 60)
    print("🤖 MYAI - Advanced AI Assistant")
    print("=" * 60)
    print("Type 'quit' to exit, 'clear' to clear conversation history")
    print("Type 'help' for more commands")
    print("-" * 60)

def print_help():
    print("\n📖 Available Commands:")
    print("  quit/exit  - Exit the program")
    print("  clear      - Clear conversation history")
    print("  help       - Show this help message")
    print("  stats      - Show conversation statistics")
    print("-" * 40)

def main():
    # Initialize the AI
    ai = MyAI()
    
    # Print header
    print_header()
    
    # Check if API key is set
    if ai.api_key == "your-api-key-here":
        print("⚠️  Please set your OpenAI API key in the code first!")
        print("   Get your key from: https://platform.openai.com/api-keys")
        return
    
    message_count = 0
    
    while True:
        try:
            # Get user input
            user_input = input("\n🧑 You: ").strip()
            
            # Handle special commands
            if user_input.lower() in ['quit', 'exit']:
                print("\n👋 Thanks for using MyAI! Goodbye!")
                break
                
            elif user_input.lower() == 'clear':
                ai.clear_history()
                message_count = 0
                continue
                
            elif user_input.lower() == 'help':
                print_help()
                continue
                
            elif user_input.lower() == 'stats':
                print(f"\n📊 Conversation Stats:")
                print(f"   Messages exchanged: {message_count}")
                print(f"   History length: {len(ai.conversation_history)} messages")
                continue
                
            elif not user_input:
                print("💭 Please enter a message...")
                continue
            
            # Show thinking animation
            print("🤖 MyAI: Thinking", end="", flush=True)
            for i in range(3):
                print(".", end="", flush=True)
                import time
                time.sleep(0.3)
            print("\r" + " " * 20 + "\r", end="", flush=True)
            
            # Get AI response
            response = ai.chat(user_input)
            
            # Print response with timestamp
            timestamp = datetime.now().strftime("%H:%M")
            print(f"🤖 MyAI [{timestamp}]: {response}")
            
            message_count += 1
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {str(e)}")

if __name__ == "__main__":
    main()
