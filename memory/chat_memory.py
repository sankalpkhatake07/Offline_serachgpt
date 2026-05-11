chat_history = []


def save_message(role, content):

    chat_history.append({
        "role": role,
        "content": content
    })

    # Keep only last 4 messages
    if len(chat_history) > 4:
        chat_history.pop(0)


def get_memory():

    memory_text = ""

    for msg in chat_history:

        memory_text += f"{msg['role']}: {msg['content']}\n"

    return memory_text