importScripts('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest');

const MODEL_PATH = `yolov5n_web_model/model.json`;
const LABELS_PATH = `yolov5n_web_model/labels.json`;
const INPUT_MODEL_DIMENSION = 640;
const CLASS_THRESHOLD = 0.4;


let _labels = [];
let _model = null;

async function loadModelAndLabels() {
    await tf.ready();

    _labels = await (await fetch(LABELS_PATH)).json();
    _model = await tf.loadGraphModel(MODEL_PATH);

    // Aquecimento do modelo   
    const dummyInput = tf.ones(_model.inputs[0].shape);
    await _model.executeAsync(dummyInput);
    // Limpar a memória do tensor dummyInput
    tf.dispose(dummyInput);

    postMessage({type: 'model-loaded' });

}

// Pre processamento da imagem para o modelo YOLOv5
// tf.browser.fromPixels() converte a imagem para um tensor [H, W, 3]
// tf.image.resizeBilinear(): redimensiona a imagem para [INPUT_MODEL_DIMENSION, INPUT_MODEL_DIMENSION] pixels
// .div(255): normaliza os valores dos pixels para o intervalo [0, 1]
// .expandDims(0): adiciona uma dimensão batch para [1, H, W, 3]
// Uso de tf.tidy() garante que tensores temporarios sejam descartados automaticamente, evitando vazamentos de memória
function preprocessImage(input) {
    return tf.tidy(() => {
        const image = tf.browser.fromPixels(input);
        return tf.image.resizeBilinear(image, [INPUT_MODEL_DIMENSION, INPUT_MODEL_DIMENSION]).div(255).expandDims(0);
    });
}

async function runInference(tensor) {
    const output = await _model.executeAsync(tensor);
    tf.dispose(tensor); // Limpar a memória do tensor de entrada

    //Assume que as 3 primeiras saídas são:
    // caixas: (boxes), pontuações: (scores), classes: (classes)
    const [boxes, scores, classes] = output.slice(0, 3); // Desestruturar a saída do modelo conforme necessário
    const [boxesData, scoresData, classesData] = await Promise.all([
        boxes.data(),
        scores.data(),
        classes.data()
    ]);

    output.forEach(t => t.dispose()); // Limpar a memória dos tensores de saída

    return {
        boxes: boxesData,
        scores: scoresData,
        classes: classesData
    };
}

// Filtra e processa as predições do modelo
// - Aplica o limiar de confiança (CLASS_THRESHOLD)
// - Filtra apenas a classe 'kite'
// - Converte as coordenadas normlizadas para coordenadas de pixel da imagem original
// - Calcula a posição central da caixa delimitadora para o alvo

// Uso de generator (function*) 
// - Permite enviar cada predição assim que processada, sem criar lista intermediária

function* processPredictions({ boxes, scores, classes }, width, height) {
    for (let i = 0; i < scores.length; i++) {
        if (scores[i] < CLASS_THRESHOLD) continue;

        const label = _labels[classes[i]];
        if (label !== 'kite') continue;

        let [x1, y1, x2, y2] = boxes.slice(i * 4, (i + 1) * 4);
        x1 *= width;
        y1 *= height;
        x2 *= width;
        y2 *= height;

        const boxWidth = x2 - x1;
        const boxHeight = y2 - y1;
        const centerX = x1 + boxWidth / 2;
        const centerY = y1 + boxHeight / 2;

        yield {
            x: centerX,
            y: centerY,
            score: (scores[i] * 100).toFixed(2) // Convertendo para porcentagem
        };

    }
}


loadModelAndLabels()


self.onmessage = async ({ data }) => {
    if (data.type !== 'predict') return
    if (!_model) return

    const input = preprocessImage(data.image);
    const { width, height } = data.image;

    const interfaceResults = await runInference(input);

    for (const prediction of processPredictions(interfaceResults, width, height)) {
        postMessage({
            type: 'prediction',
            x: prediction.x,
            y: prediction.y,
            score: prediction.score
        });
    }

};

console.log('🧠 YOLOv5n Web Worker initialized');
