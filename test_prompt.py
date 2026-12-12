import unittest

from prompt import PromptBuilder


def user(message):
    return {"senderId": "user", "message": message}


def reply(message):
    return {"senderId": None, "message": message}


class PromptBudgetTest(unittest.TestCase):
    def test_keeps_recent_question_and_answer_together(self):
        builder = PromptBuilder("Support role")
        history = [user("too old " * 100), user("Which certificate?"), reply("Company certificate"), user("Where is it?")]
        expected = builder.get_qwen_prompt("VPN reference", history[1:]).encode()
        prompt, rows, trimmed = builder.fit_qwen_prompt(
            str.encode, len(expected), article="VPN reference", chat_history=history
        )
        self.assertEqual((prompt, rows, trimmed), (expected, 3, False))

    def test_drops_old_turns_before_current_evidence(self):
        builder = PromptBuilder("Support role")
        article = "Current evidence: VPN code E42 requires a certificate."
        history = [user("old question" * 100), reply("stale answer"), user("How do I fix E42?")]
        budget = len(builder.get_qwen_prompt(article, history[-1:]).encode())
        prompt, rows, trimmed = builder.fit_qwen_prompt(str.encode, budget, article=article, chat_history=history)
        self.assertEqual((rows, trimmed), (1, False))
        self.assertIn(article.encode(), prompt)
        self.assertIn(b"How do I fix E42?", prompt)
        self.assertNotIn(b"stale answer", prompt)
        self.assertLessEqual(len(prompt), budget)

    def test_clips_oversized_article_without_losing_latest_question(self):
        builder = PromptBuilder("Support role")
        history = [user("What is the VPN process?"), reply("old answer")]
        article = "Prosedur VPN: perbarui sertifikat. " + "Bukti pelengkap. " * 200
        prompt, rows, trimmed = builder.fit_qwen_prompt(str.encode, 200, article=article, chat_history=history)
        self.assertEqual((rows, trimmed), (1, True))
        self.assertIn(b"Prosedur VPN: perbarui sertifikat.", prompt)
        self.assertIn(b"What is the VPN process?", prompt)
        self.assertLessEqual(len(prompt), 200)

    def test_rejects_budget_that_cannot_fit_evidence_or_latest_question(self):
        history = [user("E42?")]
        builder = PromptBuilder("Support role", article="VPN evidence", chat_history=history)
        budget = len(builder.get_qwen_prompt("", history).encode())
        with self.assertRaisesRegex(ValueError, "No article evidence fits"):
            builder.fit_qwen_prompt(str.encode, budget)
        with self.assertRaisesRegex(ValueError, "latest message exceed"):
            builder.fit_qwen_prompt(str.encode, budget - 1)


if __name__ == "__main__":
    unittest.main()
