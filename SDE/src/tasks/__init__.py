from src.tasks.debate import SingleDebateTask, NlDebateTask, CipherDebateTask, SDEDebateTask
from src.tasks.utils import update_hidden_dim


def method_to_task_cls(task_type, method):
    if task_type == "debate":
        m = {
            "single": SingleDebateTask,
            "nl": NlDebateTask,
            "cipher": CipherDebateTask,
            "sde": SDEDebateTask,
        }
    elif task_type == "ia":
        from src.tasks.ia import SingleIATask, NlIATask, CipherIATask, SDEIATask
        m = {
            "single": SingleIATask,
            "nl": NlIATask,
            "cipher": CipherIATask,
            "sde": SDEIATask,
        }
    elif task_type == "workflow":
        from src.tasks.workflow import (
            SingleWorkflowTask, NlWorkflowTask, CipherWorkflowTask, SDEWorkflowTask,
        )
        m = {
            "single": SingleWorkflowTask,
            "nl": NlWorkflowTask,
            "cipher": CipherWorkflowTask,
            "sde": SDEWorkflowTask,
        }
    else:
        raise NotImplementedError(f"Task type {task_type} is not implemented.")
    if method not in m:
        raise NotImplementedError(f"Method {method} is not implemented for task type {task_type}.")
    return m[method]
