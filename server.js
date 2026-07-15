import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3000;

// Increase payload limit for base64 image uploads
app.use(express.json({ limit: '10mb' }));
app.use(express.urlencoded({ limit: '10mb', extended: true }));

// Serve static files from root directory
app.use(express.static(__dirname));

// Lazy-initialized Gemini client
let aiInstance = null;
function getGeminiClient() {
  if (!aiInstance) {
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      throw new Error('GEMINI_API_KEY environment variable is not set. Please configure it in Settings > Secrets.');
    }
    aiInstance = new GoogleGenAI({
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiInstance;
}

// Structured output schema for financial transactions
const transactionSchema = {
  type: Type.OBJECT,
  properties: {
    type: {
      type: Type.STRING,
      enum: ["income", "expense"],
      description: "Type of transaction. Must be either 'income' or 'expense'."
    },
    name: {
      type: Type.STRING,
      description: "A clear, brief description of the transaction (e.g., 'Makan Bakso', 'Gaji Bulanan', 'Beli Kopi'). Max 35 characters."
    },
    amount: {
      type: Type.INTEGER,
      description: "Transaction amount in IDR (integer without decimals)."
    },
    cat: {
      type: Type.STRING,
      enum: [
        "Gaji", "Freelance", "Bisnis", "Bonus", // Income
        "Makan", "Transport", "Nongkrong", "Tagihan", "Belanja", "Investasi", "Self-improvement", "Lainnya" // Expense
      ],
      description: "Best fitting category matching the transaction."
    },
    date: {
      type: Type.STRING,
      description: "Transaction date in YYYY-MM-DD format. Infer or match the receipt date; if absent, default to the current date."
    },
    note: {
      type: Type.STRING,
      description: "Any optional details or notes (e.g., item details, merchant name)."
    }
  },
  required: ["type", "name", "amount", "cat", "date"]
};

// API Endpoint: Parse financial text/speech transcripts
app.post('/api/ai/parse-text', async (req, res) => {
  try {
    const { text, currentDate } = req.body;
    if (!text) {
      return res.status(400).json({ error: 'Text prompt is required.' });
    }

    const ai = getGeminiClient();
    const systemInstruction = `Kamu adalah asisten keuangan pintar Indonesia untuk aplikasi Budget Tracker. 
Analisis teks yang diinput pengguna dan ekstrak menjadi data transaksi terstruktur.
Hari ini adalah tanggal: ${currentDate || new Date().toISOString().split('T')[0]}.
Gunakan klasifikasi kategori yang tersedia:
- Pemasukan (income): Gaji, Freelance, Bisnis, Bonus
- Pengeluaran (expense): Makan, Transport, Nongkrong, Tagihan, Belanja, Investasi, Self-improvement, Lainnya
Pastikan nama, tipe, kategori, jumlah Rupiah (tanpa desimal/simbol), dan tanggal transaksi diekstrak secara akurat.`;

    const response = await ai.models.generateContent({
      model: 'gemini-3.5-flash',
      contents: `Ekstrak transaksi dari kalimat ini: "${text}"`,
      config: {
        systemInstruction,
        responseMimeType: 'application/json',
        responseSchema: transactionSchema,
        temperature: 0.1,
      }
    });

    const result = JSON.parse(response.text.trim());
    res.json({ success: true, transaction: result });
  } catch (error) {
    console.error('Error parsing text:', error);
    res.status(500).json({ success: false, error: error.message });
  }
});

// API Endpoint: Scan and parse receipt/bill photo (OCR + smart extraction)
app.post('/api/ai/parse-receipt', async (req, res) => {
  try {
    const { image, mimeType, currentDate } = req.body;
    if (!image) {
      return res.status(400).json({ error: 'Base64 image is required.' });
    }

    const ai = getGeminiClient();
    const systemInstruction = `Kamu adalah asisten OCR dan analisis struk belanja pintar Indonesia.
Analisis foto struk, invoice, tagihan, atau bill belanja yang dikirimkan pengguna.
Ekstrak total transaksi akhir (nominal pembelanjaan total), nama merchant/kegiatan, kategori pembelanjaan, dan tanggal struk.
Hari ini adalah tanggal: ${currentDate || new Date().toISOString().split('T')[0]}.

Gunakan klasifikasi kategori yang tersedia:
- Pengeluaran (expense): Makan, Transport, Nongkrong, Tagihan, Belanja, Investasi, Self-improvement, Lainnya
- Pemasukan (income): Gaji, Freelance, Bisnis, Bonus (struk biasanya adalah pengeluaran, gunakan expense kecuali jelas-jelas itu bukti penerimaan pemasukan).

Keluarkan hasil analisis dalam format JSON terstruktur yang akurat.`;

    const imagePart = {
      inlineData: {
        mimeType: mimeType || 'image/jpeg',
        data: image
      }
    };

    const textPart = {
      text: 'Ekstrak data transaksi dari struk belanja ini.'
    };

    const response = await ai.models.generateContent({
      model: 'gemini-3.5-flash',
      contents: { parts: [imagePart, textPart] },
      config: {
        systemInstruction,
        responseMimeType: 'application/json',
        responseSchema: transactionSchema,
        temperature: 0.1,
      }
    });

    const result = JSON.parse(response.text.trim());
    res.json({ success: true, transaction: result });
  } catch (error) {
    console.error('Error parsing receipt:', error);
    res.status(500).json({ success: false, error: error.message });
  }
});

// Serve index.html for any other route as fallback
app.get('*', (req, res) => {
  res.sendFile(path.join(__dirname, 'index.html'));
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Server running on port ${PORT}`);
});
