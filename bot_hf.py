import os
import asyncio
from typing import Dict, List, Any

import aiohttp
import discord
from discord import app_commands
from discord.ext import commands

# ---- Config via environment variables ----
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")  # required
MOD_CHANNEL_ID = int(os.getenv("MOD_CHANNEL_ID", "0"))  # required: channel where reports go
TOXICITY_THRESHOLD = float(os.getenv("TOXICITY_THRESHOLD", "0.65"))
HF_MODEL = os.getenv("HF_MODEL", "unitary/toxic-bert")  # can change to other text-classification models
HF_TOKEN = os.getenv("HF_TOKEN")  # optional, but recommended (free key)

API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"

# Keep the same label priority list for consistent ordering
toxicity_labels_priority = [
    "toxic", "severe_toxic", "obscene", "insult", "identity_hate", "threat"
]

# ---- HTTP client (one session for the bot lifetime) ----
http_session: aiohttp.ClientSession | None = None

async def get_session() -> aiohttp.ClientSession:
    global http_session
    if http_session is None or http_session.closed:
        headers = {"Accept": "application/json"}
        if HF_TOKEN:
            headers["Authorization"] = f"Bearer {HF_TOKEN}"
        http_session = aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=25))
    return http_session

# ---- HF Inference API helpers ----
async def hf_score_text(text: str) -> Dict[str, float]:
    """
    Calls Hugging Face Inference API for text-classification and returns {label: score}.
    Handles both 'return_all_scores=True' style (list[list[...]] ) and simple list[...].
    """
    if not text.strip():
        return {}

    payload = {
        "inputs": text,
        # options.wait_for_model lets free-tier spin the model up if sleeping
        "options": {"wait_for_model": True}
    }

    session = await get_session()

    # simple retry with backoff for cold starts / 503s
    for attempt in range(4):
        try:
            async with session.post(API_URL, json=payload) as r:
                data = await r.json()
                if r.status == 200:
                    return _parse_hf_response(data)
                # If model is loading or rate-limited, brief backoff
                if r.status in (503, 529):
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                # Sometimes the API returns {"error": "..."} with 200/400
                err = data if isinstance(data, dict) else {"error": "Unknown error"}
                print("HF API error:", err)
                break
        except asyncio.TimeoutError:
            await asyncio.sleep(1.0 * (attempt + 1))
        except Exception as e:
            print("HF API exception:", repr(e))
            await asyncio.sleep(1.0 * (attempt + 1))

    # Fallback (no scores)
    return {}

def _parse_hf_response(data: Any) -> Dict[str, float]:
    # Possible shapes:
    # 1) [[{label, score}, ...]]  (return_all_scores)  -> pick first row
    # 2) [{label, score}, ...]    (top-k)             -> use as is
    # 3) {"error": "..."}                              -> empty
    # We transform to {label.lower(): score}
    if isinstance(data, list):
        if len(data) > 0 and isinstance(data[0], list):
            row = data[0]
            return {item["label"].lower(): float(item["score"]) for item in row if "label" in item}
        if len(data) > 0 and isinstance(data[0], dict):
            return {item["label"].lower(): float(item["score"]) for item in data if "label" in item}
    return {}

def highest_score(scores: Dict[str, float]) -> float:
    return max(scores.values()) if scores else 0.0

def format_scores(scores: Dict[str, float]) -> str:
    if not scores:
        return "No scores."
    def sort_key(k):
        pri = toxicity_labels_priority.index(k) if k in toxicity_labels_priority else 999
        return (-scores[k], pri, k)
    parts = [f"**{k}**: {scores[k]:.2f}" for k in sorted(scores.keys(), key=sort_key)]
    return " • ".join(parts)

# ---- Bot setup ----
intents = discord.Intents.default()
intents.message_content = False  # privacy: we only analyze reported messages
intents.members = True
bot = commands.Bot(command_prefix="!", intents=intents)

report_ctx_menu = app_commands.ContextMenu(
    name="Report message",
    callback=None
)

class ModActionView(discord.ui.View):
    def __init__(self, target_message: discord.Message, reporter: discord.User, author: discord.User, reason_summary: str):
        super().__init__(timeout=3600)
        self.target_message = target_message
        self.reporter = reporter
        self.author = author
        self.reason_summary = reason_summary
        self.resolved = False

    def _is_mod(self, interaction: discord.Interaction) -> bool:
        perms = interaction.user.guild_permissions
        return bool(perms.manage_messages or perms.kick_members or perms.ban_members or perms.administrator)

    async def _ensure_mod(self, interaction: discord.Interaction) -> bool:
        if not self._is_mod(interaction):
            await interaction.response.send_message("You need moderation permissions to use these buttons.", ephemeral=True)
            return False
        return True

    async def _mark_resolved(self, interaction: discord.Interaction, note: str):
        if self.resolved:
            await interaction.response.send_message("This report is already resolved.", ephemeral=True)
            return
        self.resolved = True
        for child in self.children:
            child.disabled = True
        await interaction.response.edit_message(view=self)
        await interaction.followup.send(note, ephemeral=True)

    @discord.ui.button(label="Delete", style=discord.ButtonStyle.danger)
    async def delete_button(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await self._ensure_mod(interaction): return
        try:
            await self.target_message.delete()
            await self._mark_resolved(interaction, "Message deleted. ✅")
        except discord.Forbidden:
            await interaction.response.send_message("I don't have permission to delete that message.", ephemeral=True)
        except discord.NotFound:
            await self._mark_resolved(interaction, "Message was already deleted.")

    @discord.ui.button(label="Warn (DM)", style=discord.ButtonStyle.secondary)
    async def warn_button(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await self._ensure_mod(interaction): return
        try:
            dm = await self.author.create_dm()
            await dm.send(
                f"Hi, your message in **{interaction.guild.name}** was reported for potentially harmful content.\n"
                f"**Summary:** {self.reason_summary}\n"
                f"Please review the server rules and keep things respectful."
            )
            await self._mark_resolved(interaction, "User warned by DM. ✅")
        except discord.Forbidden:
            await interaction.response.send_message("Couldn't DM the user (privacy settings).", ephemeral=True)

    @discord.ui.button(label="Ignore", style=discord.ButtonStyle.primary)
    async def ignore_button(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not await self._ensure_mod(interaction): return
        await self._mark_resolved(interaction, "Report ignored. ✅")

async def send_report_card(message: discord.Message, reporter: discord.User, scores: Dict[str, float]):
    if MOD_CHANNEL_ID == 0:
        return
    mod_channel = message.guild.get_channel(MOD_CHANNEL_ID) or await bot.fetch_channel(MOD_CHANNEL_ID)
    if not isinstance(mod_channel, (discord.TextChannel, discord.Thread, discord.ForumChannel)):
        return

    score_top = highest_score(scores)
    violated = score_top >= TOXICITY_THRESHOLD
    verdict = "⚠️ Potential Violation" if violated else "🟨 Needs Review"

    jump_link = message.jump_url
    content_preview = message.content[:400] + ("…" if len(message.content) > 400 else "")
    score_line = format_scores(scores)

    embed = discord.Embed(
        title=f"{verdict} — Reported Message",
        description=f"{content_preview}" if content_preview else "*<no text content>*",
        color=discord.Color.red() if violated else discord.Color.orange()
    )
    embed.add_field(name="Scores", value=score_line or "—", inline=False)
    embed.add_field(name="Threshold", value=f"{TOXICITY_THRESHOLD:.2f}", inline=True)
    embed.add_field(name="Top Score", value=f"{score_top:.2f}", inline=True)
    embed.add_field(name="Message", value=f"[Jump to message]({jump_link})", inline=False)
    embed.set_footer(text=f"Author: {message.author} • Reporter: {reporter}")

    view = ModActionView(message, reporter, message.author, reason_summary=score_line)
    await mod_channel.send(embed=embed, view=view)

@report_ctx_menu.callback
async def report_message(interaction: discord.Interaction, message: discord.Message):
    await interaction.response.send_message("Thanks—your report was sent to the mod team.", ephemeral=True)

    text = message.content or ""
    scores = await hf_score_text(text)
    try:
        await send_report_card(message, interaction.user, scores)
    except Exception as e:
        print("Error sending report card:", repr(e))

@bot.event
async def on_ready():
    try:
        bot.tree.add_command(report_ctx_menu)
        await bot.tree.sync()
        print(f"✅ Logged in as {bot.user} (ID: {bot.user.id})")
        print("✅ Context menu 'Report message' registered.")
        if MOD_CHANNEL_ID == 0:
            print("⚠️ MOD_CHANNEL_ID not set. Reports will not be delivered.")
    except Exception as e:
        print("Startup error:", e)

async def _shutdown_session():
    global http_session
    if http_session and not http_session.closed:
        await http_session.close()

def main():
    if not DISCORD_TOKEN:
        raise SystemExit("Set DISCORD_TOKEN env var.")
    try:
        bot.run(DISCORD_TOKEN)
    finally:
        # Ensure session closes on exit
        try:
            asyncio.run(_shutdown_session())
        except Exception:
            pass

if __name__ == "__main__":
    main()
