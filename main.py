
import logging
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters

from app.graph import app
from configs import settings

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)


async def start_command(update: Update, context):
    """Handles the /start command."""
    await update.message.reply_text("Здравствуйте! Я Алекс, ваш AI-агент, построенный на LangGraph. Чем могу помочь?")


async def handle_message(update: Update, context):
    """Handles incoming text messages by invoking the LangGraph app."""
    user_message = update.message.text
    chat_id = str(update.effective_chat.id)
    logger.info(f"ChatID {chat_id} said: {user_message}")

    # The input to our graph is a dictionary with the question
    inputs = {"question": user_message}

    # Invoke the graph
    # The `app.stream()` method can be used for streaming responses
    final_state = app.invoke(inputs)
    bot_response = final_state.get("generation", "Произошла непредвиденная ошибка.")

    await update.message.reply_text(bot_response)
    logger.info(f"Bot responded to ChatID {chat_id}: {bot_response}")


def main():
    """Runs the bot."""
    if not settings.TELEGRAM_BOT_TOKEN:
        logger.error("TELEGRAM_BOT_TOKEN not found in .env file or configs.")
        print(f"DEBUG: TELEGRAM_BOT_TOKEN value: {settings.TELEGRAM_BOT_TOKEN}") # ADDED DEBUG LINE
        return

    application = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("Bot started polling...")
    application.run_polling()


if __name__ == "__main__":
    main()
