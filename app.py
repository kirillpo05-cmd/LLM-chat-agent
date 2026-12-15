from flask import Flask, render_template, request, jsonify

import config
from preprocessing import MessagePreprocessor
from context_window import ContextWindowBuilder
from llm_processor import LLMProcessor
from annotation_renderer import AnnotationRenderer

app = Flask(__name__)

preprocessor = MessagePreprocessor()
context_builder = ContextWindowBuilder()
llm_processor = LLMProcessor()
annotation_renderer = AnnotationRenderer()


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/reset", methods=["POST"])
def reset():
    context_builder.reset()
    llm_processor._explained_terms.clear()
    return jsonify({"status": "ok"})


@app.route("/send", methods=["POST"])
def send():
    data = request.get_json()
    sender = data.get("sender")
    message = data.get("message")

    # TODO: preprocess the incoming message
    processed = preprocessor.process(message)

    # Build the context from earlier messages only, then add this one to the history
    context = context_builder.build_context(processed, sender)
    context_builder.add_message(sender, message)

    # TODO: send context to the LLM for analysis
    llm_result = llm_processor.analyze(context)

    # TODO: render the final annotation string
    annotation = annotation_renderer.render(llm_result)

    return jsonify({"annotation": annotation})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
