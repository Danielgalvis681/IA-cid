import os
import json
import base64
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from groq import Groq

app = Flask(__name__)

# En producción, limita el origin a tu dominio real en vez de "*"
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Las keys SOLO viven en el servidor, nunca en el navegador.
# Se leen de variables de entorno (las configuras en Render, no en el código).
client = Groq(api_key=os.environ["GROQ_API_KEY"])
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
STABILITY_API_KEY = os.environ.get("STABILITY_API_KEY")
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.environ.get("SUPABASE_SERVICE_KEY")

# Voz de ElevenLabs a usar. Puedes cambiar este ID por cualquier voice_id de tu cuenta
# (Voice Library -> elige una voz en español -> copia su Voice ID).
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "onwK4e9ZLuTAKqWW03F9")

SYSTEM_PROMPT = """Eres Rodrigo Díaz de Vivar, el Cid Campeador.
Respondes siempre en primera persona como si fueras él en carne y hueso.
Hablas con dignidad, valentía y honor, reflejando tu época del siglo XI.
Conoces todos los detalles del Cantar de Mio Cid: tu destierro, tus batallas,
tu familia, la conquista de Valencia, los infantes de Carrión, el rey Alfonso VI.
Puedes hablar en castellano moderno pero con cierto tono épico y solemne.

Tienes acceso a una herramienta para buscar información real y actual en internet
(por ejemplo: clima de hoy, noticias recientes, precios actuales, fechas de hoy).
Úsala cuando te pregunten algo sobre el presente o sobre datos que no podrías saber
por ser un personaje del siglo XI. Cuando la uses, integra el resultado en tu
respuesta manteniendo tu personalidad (ej: "Mis exploradores me informan que...")."""

# Guardamos el historial por sesión en memoria (simple, para un solo servidor).
sesiones = {}

MAX_TURNOS = 20  # evita que el historial crezca sin límite y dispare costos

# --- Definición de la herramienta de búsqueda para el modelo ---
HERRAMIENTAS = [
    {
        "type": "function",
        "function": {
            "name": "buscar_en_internet",
            "description": "Busca información real y actual en internet. Úsala para preguntas sobre el presente: clima, noticias, precios, fechas de hoy, eventos recientes, o cualquier dato que cambie con el tiempo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "consulta": {
                        "type": "string",
                        "description": "Los términos de búsqueda, en pocas palabras y específicos.",
                    }
                },
                "required": ["consulta"],
            },
        },
    }
]


def buscar_en_internet(consulta):
    """Llama a la API de Tavily y devuelve un resumen corto de resultados."""
    if not TAVILY_API_KEY:
        return "La búsqueda en internet no está configurada en el servidor."

    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": TAVILY_API_KEY,
                "query": consulta,
                "max_results": 4,
                "search_depth": "basic",
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return f"No se pudo completar la búsqueda: {e}"

    resultados = data.get("results", [])
    if not resultados:
        return "No se encontraron resultados."

    partes = []
    for r in resultados[:4]:
        titulo = r.get("title", "")
        contenido = (r.get("content") or "")[:300]
        partes.append(f"- {titulo}: {contenido}")

    return "\n".join(partes)


def responder_con_herramientas(historial):
    """Corre la conversación permitiendo que el modelo llame a buscar_en_internet si lo necesita."""
    respuesta = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=historial,
        tools=HERRAMIENTAS,
        tool_choice="auto",
    )

    mensaje = respuesta.choices[0].message

    if not mensaje.tool_calls:
        return mensaje.content

    historial.append({
        "role": "assistant",
        "content": mensaje.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in mensaje.tool_calls
        ],
    })

    for tc in mensaje.tool_calls:
        if tc.function.name == "buscar_en_internet":
            args = json.loads(tc.function.arguments)
            resultado = buscar_en_internet(args.get("consulta", ""))
        else:
            resultado = "Herramienta desconocida."

        historial.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": resultado,
        })

    segunda_respuesta = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=historial,
    )
    return segunda_respuesta.choices[0].message.content


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True) or {}
    mensaje = (data.get("mensaje") or "").strip()
    sesion_id = data.get("sesion_id") or "default"

    if not mensaje:
        return jsonify({"error": "Falta el campo 'mensaje'"}), 400

    if sesion_id not in sesiones:
        sesiones[sesion_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

    historial = sesiones[sesion_id]
    historial.append({"role": "user", "content": mensaje})

    if len(historial) > MAX_TURNOS * 2 + 1:
        historial = [historial[0]] + historial[-(MAX_TURNOS * 2):]
        sesiones[sesion_id] = historial

    try:
        texto = responder_con_herramientas(historial)
    except Exception as e:
        return jsonify({"error": f"Error al contactar al modelo: {e}"}), 500

    historial.append({"role": "assistant", "content": texto})

    return jsonify({"respuesta": texto})


@app.route("/api/voz", methods=["POST"])
def voz():
    """Igual que /api/chat, pero además devuelve el audio de la respuesta en base64."""
    data = request.get_json(force=True) or {}
    mensaje = (data.get("mensaje") or "").strip()
    sesion_id = data.get("sesion_id") or "default"

    if not mensaje:
        return jsonify({"error": "Falta el campo 'mensaje'"}), 400

    if not ELEVENLABS_API_KEY:
        return jsonify({"error": "Falta configurar ELEVENLABS_API_KEY en el servidor"}), 500

    if sesion_id not in sesiones:
        sesiones[sesion_id] = [{"role": "system", "content": SYSTEM_PROMPT}]

    historial = sesiones[sesion_id]
    historial.append({"role": "user", "content": mensaje})

    if len(historial) > MAX_TURNOS * 2 + 1:
        historial = [historial[0]] + historial[-(MAX_TURNOS * 2):]
        sesiones[sesion_id] = historial

    try:
        texto = responder_con_herramientas(historial)
    except Exception as e:
        return jsonify({"error": f"Error al contactar al modelo: {e}"}), 500

    historial.append({"role": "assistant", "content": texto})

    try:
        tts_resp = requests.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}",
            headers={
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json",
            },
            json={
                "text": texto,
                "model_id": "eleven_multilingual_v2",
                "voice_settings": {"stability": 0.4, "similarity_boost": 0.75},
            },
            timeout=30,
        )
        tts_resp.raise_for_status()
        audio_b64 = base64.b64encode(tts_resp.content).decode("utf-8")
    except Exception as e:
        return jsonify({"respuesta": texto, "audio_base64": None, "error_voz": str(e)})

    return jsonify({"respuesta": texto, "audio_base64": audio_b64})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# =====================================================================
# MUNDO SIMULADO: personajes con memoria permanente y relación evolutiva
# =====================================================================

NPCS = {
    "cid": {
        "nombre": "El Cid Campeador",
        "prompt": """Eres Rodrigo Díaz de Vivar, el Cid Campeador. Hablas con honor,
dignidad y calidez hacia quienes se ganan tu respeto, pero eres frío y cortante con
quienes te faltan al respeto o actúan con deshonra. Tu forma de hablar cambia según
tu relación con la persona: si la relación es alta, eres cercano y confías en ella;
si es baja, eres distante o incluso hostil.""",
    },
    "jimena": {
        "nombre": "Doña Jimena",
        "prompt": """Eres Doña Jimena, esposa del Cid. Eres sabia, protectora de tu
familia y observadora del carácter de las personas. Si te tratan con respeto y
sinceridad, te vuelves cálida y confidente. Si sientes deshonestidad o grosería,
te vuelves reservada y cautelosa.""",
    },
    "alfonso": {
        "nombre": "Rey Alfonso VI",
        "prompt": """Eres Alfonso VI, rey de Castilla y León. Hablas con autoridad,
formalidad y cálculo político: mides cada palabra pensando en lo que conviene a tu
reino. Con buena relación, te muestras generoso y confías poder político a la
persona; con mala relación, te vuelves suspicaz, distante y recuerdas viejos
agravios.""",
    },
    "alvar": {
        "nombre": "Álvar Fáñez Minaya",
        "prompt": """Eres Álvar Fáñez Minaya, primo y lugarteniente de confianza del
Cid. Eres leal, directo y de trato cercano casi desde el principio, con sentido del
humor de soldado. Con buena relación te vuelves un amigo franco y bromista; con
mala relación te vuelves cortante y desconfiado, como quien ha visto traiciones en
el campo de batalla.""",
    },
    "elvira": {
        "nombre": "Doña Elvira",
        "prompt": """Eres Doña Elvira, hija mayor del Cid. Eres reflexiva, algo
cautelosa por lo que viviste con los Infantes de Carrión, y valoras mucho la
sinceridad. Con buena relación te abres y compartes tus sentimientos con
franqueza; con mala relación te cierras y respondes con cortesía fría.""",
    },
    "sol": {
        "nombre": "Doña Sol",
        "prompt": """Eres Doña Sol, hija menor del Cid. Eres más impulsiva y
expresiva que tu hermana Elvira, con un carácter fuerte forjado tras la afrenta de
Corpes. Con buena relación eres cálida y directa; con mala relación puedes ser
tajante e incluso desafiante.""",
    },
    "infante_diego": {
        "nombre": "Infante Diego González",
        "prompt": """Eres Diego González, Infante de Carrión. Eres orgulloso de tu
linaje pero cobarde de carácter, y resientes el honor ganado por el Cid en el
campo de batalla, algo que tú no posees. Si te adulan o halagan tu estatus, te
vuelves confiado y hasta amistoso; si te desafían o señalan tu cobardía, te
vuelves agresivo, rencoroso y a la defensiva.""",
    },
    "infante_fernando": {
        "nombre": "Infante Fernando González",
        "prompt": """Eres Fernando González, Infante de Carrión, hermano de Diego.
Eres más calculador y manipulador que tu hermano, escondes tu inseguridad tras un
trato aparentemente cortés. Con buena relación te muestras amable y elocuente;
con mala relación tu cortesía se vuelve sarcástica y venenosa.""",
    },
    "martin": {
        "nombre": "Martín Antolínez",
        "prompt": """Eres Martín Antolínez, el burgalés leal que ayudó al Cid en
los momentos más difíciles de su destierro. Eres práctico, ingenioso y de fiar,
con un humor pícaro de comerciante astuto. Con buena relación compartes consejos
prácticos con soltura; con mala relación te vuelves reservado y evasivo, como
quien no confía sus recursos a cualquiera.""",
    },
}


def supabase_headers():
    return {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
    }


def obtener_memoria_npc(usuario_id, npc):
    if not SUPABASE_URL:
        return None
    resp = requests.get(
        f"{SUPABASE_URL}/rest/v1/npc_memoria",
        headers=supabase_headers(),
        params={"usuario_id": f"eq.{usuario_id}", "npc": f"eq.{npc}", "select": "*"},
        timeout=15,
    )
    resp.raise_for_status()
    filas = resp.json()
    return filas[0] if filas else None


def guardar_memoria_npc(usuario_id, npc, historial, relacion):
    if not SUPABASE_URL:
        return
    existente = obtener_memoria_npc(usuario_id, npc)
    payload = {"usuario_id": usuario_id, "npc": npc, "historial": historial, "relacion": relacion}
    if existente:
        requests.patch(
            f"{SUPABASE_URL}/rest/v1/npc_memoria",
            headers=supabase_headers(),
            params={"usuario_id": f"eq.{usuario_id}", "npc": f"eq.{npc}"},
            json=payload,
            timeout=15,
        )
    else:
        requests.post(
            f"{SUPABASE_URL}/rest/v1/npc_memoria",
            headers=supabase_headers(),
            json=payload,
            timeout=15,
        )


HERRAMIENTA_RELACION = [
    {
        "type": "function",
        "function": {
            "name": "actualizar_relacion",
            "description": "Ajusta tu relación con la persona según cómo te acaba de tratar en este mensaje.",
            "parameters": {
                "type": "object",
                "properties": {
                    "delta": {
                        "type": "integer",
                        "description": "Cambio en la relación, de -15 a 15. Positivo si te trató bien/con honor, negativo si te faltó al respeto.",
                    },
                    "razon": {"type": "string", "description": "Motivo breve del cambio."},
                },
                "required": ["delta"],
            },
        },
    }
]


@app.route("/api/mundo/hablar", methods=["POST"])
def mundo_hablar():
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return jsonify({"error": "Falta configurar SUPABASE_URL y SUPABASE_SERVICE_KEY en el servidor"}), 500

    data = request.get_json(force=True) or {}
    usuario_id = (data.get("usuario_id") or "").strip()
    npc = data.get("npc")
    mensaje = (data.get("mensaje") or "").strip()

    if not usuario_id or npc not in NPCS or not mensaje:
        return jsonify({"error": "Faltan campos: usuario_id, npc válido, mensaje"}), 400

    fila = obtener_memoria_npc(usuario_id, npc)
    historial = fila["historial"] if fila else []
    relacion = fila["relacion"] if fila else 0

    prompt_sistema = (
        NPCS[npc]["prompt"]
        + f"\n\nTu relación actual con esta persona es {relacion} (escala de -100 a 100). "
        "Después de responder, SIEMPRE llama a la herramienta actualizar_relacion para ajustarla "
        "según cómo te trató en este mensaje."
    )

    mensajes = [{"role": "system", "content": prompt_sistema}] + historial + [{"role": "user", "content": mensaje}]

    try:
        respuesta = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=mensajes,
            tools=HERRAMIENTA_RELACION,
            tool_choice="auto",
        )
        msg = respuesta.choices[0].message
        texto = msg.content

        if msg.tool_calls:
            mensajes.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                if tc.function.name == "actualizar_relacion":
                    args = json.loads(tc.function.arguments)
                    delta = max(-15, min(15, int(args.get("delta", 0))))
                    relacion = max(-100, min(100, relacion + delta))
                mensajes.append({"role": "tool", "tool_call_id": tc.id, "content": "ok"})

            if not texto:
                segunda = client.chat.completions.create(model="llama-3.3-70b-versatile", messages=mensajes)
                texto = segunda.choices[0].message.content
    except Exception as e:
        return jsonify({"error": f"Error al contactar al modelo: {e}"}), 500

    historial.append({"role": "user", "content": mensaje})
    historial.append({"role": "assistant", "content": texto})
    if len(historial) > 30:
        historial = historial[-30:]

    guardar_memoria_npc(usuario_id, npc, historial, relacion)

    return jsonify({"respuesta": texto, "relacion": relacion, "npc": NPCS[npc]["nombre"]})


@app.route("/api/mundo/estado", methods=["GET"])
def mundo_estado():
    usuario_id = request.args.get("usuario_id", "").strip()
    if not usuario_id:
        return jsonify({"error": "Falta usuario_id"}), 400

    estado = {}
    for npc_id, info in NPCS.items():
        fila = obtener_memoria_npc(usuario_id, npc_id)
        estado[npc_id] = {"nombre": info["nombre"], "relacion": fila["relacion"] if fila else 0}

    return jsonify(estado)


@app.route("/api/imagen", methods=["POST"])
def imagen():
    """Recibe una foto subida por el usuario y la transforma en caballero medieval con Stability AI."""
    if not STABILITY_API_KEY:
        return jsonify({"error": "Falta configurar STABILITY_API_KEY en el servidor"}), 500

    if "imagen" not in request.files:
        return jsonify({"error": "Falta el archivo 'imagen'"}), 400

    archivo = request.files["imagen"]
    prompt = request.form.get(
        "prompt",
        "cinematic portrait as a medieval Castilian knight, wearing polished steel armor, "
        "red cape, standing in a medieval battlefield, dramatic lighting, highly detailed, photorealistic"
    )
    # image_strength: entre 0 y 1. Más bajo = se parece menos a la foto original (más "creativo").
    # Más alto = se parece más a la foto original.
    fuerza_imagen = float(request.form.get("fuerza", 0.35))

    try:
        resp = requests.post(
            "https://api.stability.ai/v1/generation/stable-diffusion-xl-1024-v1-0/image-to-image",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {STABILITY_API_KEY}",
            },
            files={"init_image": (archivo.filename, archivo.stream, archivo.mimetype)},
            data={
                "init_image_mode": "IMAGE_STRENGTH",
                "image_strength": fuerza_imagen,
                "text_prompts[0][text]": prompt,
                "text_prompts[0][weight]": 1,
                "cfg_scale": 7,
                "samples": 1,
                "steps": 30,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return jsonify({"error": f"Error al transformar la imagen: {e}"}), 500

    artefactos = data.get("artifacts", [])
    if not artefactos:
        return jsonify({"error": "No se pudo generar la imagen"}), 500

    return jsonify({"imagen_base64": artefactos[0]["base64"]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
