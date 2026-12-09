using System.Diagnostics;
using System.Text.Json;
using DeafSpeakerMvc.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

namespace DeafSpeakerMvc.Services;

public sealed class OnnxSignService : IOnnxSignService
{
    private const int InputSize = 224;
    private const string InputTensorName = "input";

    private static readonly string[] ModelKeys =
    {
        "ar_scratch",
        "ar_finetuned",
        "en_scratch",
        "en_finetuned"
    };

    private static readonly string[] Languages = { "ar", "en" };

    private readonly Dictionary<string, InferenceSession> _sessions = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, string[]> _labelsByLanguage = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, bool> _availability = new(StringComparer.OrdinalIgnoreCase);
    private readonly ILogger<OnnxSignService> _logger;
    private bool _disposed;

    public OnnxSignService(IWebHostEnvironment environment, ILogger<OnnxSignService> logger)
    {
        _logger = logger;

        string[] searchDirectories =
        {
            Path.Combine(AppContext.BaseDirectory, "OnnxModels"),
            Path.Combine(environment.ContentRootPath, "OnnxModels")
        };

        for (int i = 0; i < Languages.Length; i++)
        {
            string language = Languages[i];
            string? labelPath = ResolveFilePath(searchDirectories, $"{language}_labels.json");
            if (labelPath is not null)
            {
                string[] labels = LoadLabels(labelPath);
                if (labels.Length > 0)
                {
                    _labelsByLanguage[language] = labels;
                }
            }
        }

        for (int i = 0; i < ModelKeys.Length; i++)
        {
            string modelKey = ModelKeys[i];
            string language = ExtractLanguage(modelKey);
            bool loaded = false;

            if (_labelsByLanguage.ContainsKey(language))
            {
                string? modelPath = ResolveFilePath(searchDirectories, $"{modelKey}.onnx");
                if (modelPath is not null)
                {
                    loaded = TryLoadSession(modelKey, modelPath);
                }
            }

            _availability[modelKey] = loaded;
        }
    }

    public IReadOnlyDictionary<string, bool> GetAvailableModels()
    {
        Dictionary<string, bool> snapshot = new(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < ModelKeys.Length; i++)
        {
            string key = ModelKeys[i];
            snapshot[key] = _availability.TryGetValue(key, out bool isLoaded) && isLoaded;
        }

        return snapshot;
    }

    public PredictionResult Predict(byte[] imageBytes, string lang, string mode)
    {
        string normalizedLang = NormalizeToken(lang);
        string normalizedMode = NormalizeToken(mode);
        string modelKey = $"{normalizedLang}_{normalizedMode}";

        if (_disposed)
        {
            return CreateErrorResult(modelKey, false, "Inference service has been disposed.");
        }

        if (imageBytes is null || imageBytes.Length == 0)
        {
            return CreateErrorResult(modelKey, IsModelLoadedInternal(modelKey), "Image payload is empty.");
        }

        if (!_sessions.TryGetValue(modelKey, out InferenceSession? session) ||
            !_labelsByLanguage.TryGetValue(normalizedLang, out string[]? labels))
        {
            return CreateErrorResult(modelKey, false, $"Model '{modelKey}' is not loaded on disk.");
        }

        try
        {
            DenseTensor<float> inputTensor = BuildInputTensor(imageBytes);
            List<NamedOnnxValue> inputs = new()
            {
                NamedOnnxValue.CreateFromTensor(InputTensorName, inputTensor)
            };

            Stopwatch stopwatch = Stopwatch.StartNew();
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = session.Run(inputs);
            stopwatch.Stop();

            float[] logits = ExtractLogits(results);
            if (logits.Length == 0)
            {
                return CreateErrorResult(modelKey, true, "Model returned empty output logits.");
            }

            (int bestIndex, float bestConfidence) = ComputeTopSoftmax(logits);
            string predictedLetter = bestIndex >= 0 && bestIndex < labels.Length
                ? labels[bestIndex]
                : bestIndex.ToString();

            return new PredictionResult
            {
                Letter = predictedLetter,
                Confidence = bestConfidence,
                InferenceMs = Math.Round(stopwatch.Elapsed.TotalMilliseconds, 2),
                ModelKey = modelKey,
                IsModelLoaded = true,
                ErrorMessage = null
            };
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Inference failed for model {ModelKey}.", modelKey);
            return CreateErrorResult(modelKey, true, "Failed to run inference on frame.");
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (KeyValuePair<string, InferenceSession> entry in _sessions)
        {
            entry.Value.Dispose();
        }

        _sessions.Clear();
    }

    private bool TryLoadSession(string modelKey, string modelPath)
    {
        try
        {
            using Microsoft.ML.OnnxRuntime.SessionOptions options = new();
            options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
            InferenceSession session = new(modelPath, options);
            _sessions[modelKey] = session;
            _logger.LogInformation("Loaded ONNX model {ModelKey} from {ModelPath}.", modelKey, modelPath);
            return true;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Unable to load ONNX model {ModelKey} from {ModelPath}.", modelKey, modelPath);
            return false;
        }
    }

    private bool IsModelLoadedInternal(string modelKey)
    {
        return _availability.TryGetValue(modelKey, out bool loaded) && loaded;
    }

    private string[] LoadLabels(string filePath)
    {
        try
        {
            string json = File.ReadAllText(filePath);
            using JsonDocument document = JsonDocument.Parse(json);
            JsonElement root = document.RootElement;

            if (root.ValueKind == JsonValueKind.Array)
            {
                return ReadStringArray(root);
            }

            if (root.ValueKind == JsonValueKind.Object)
            {
                if (root.TryGetProperty("labels", out JsonElement labelsProp) && labelsProp.ValueKind == JsonValueKind.Array)
                {
                    return ReadStringArray(labelsProp);
                }

                if (root.TryGetProperty("classes", out JsonElement classesProp) && classesProp.ValueKind == JsonValueKind.Array)
                {
                    return ReadStringArray(classesProp);
                }

                if (root.TryGetProperty("idx_to_class", out JsonElement idxToClassProp) && idxToClassProp.ValueKind == JsonValueKind.Object)
                {
                    return ReadIndexMap(idxToClassProp);
                }

                return ReadIndexMap(root);
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Unable to parse labels file {FilePath}.", filePath);
        }

        return Array.Empty<string>();
    }

    private static string[] ReadStringArray(JsonElement arrayElement)
    {
        int length = arrayElement.GetArrayLength();
        string[] result = new string[length];
        int index = 0;

        foreach (JsonElement item in arrayElement.EnumerateArray())
        {
            result[index] = item.GetString() ?? string.Empty;
            index++;
        }

        return result;
    }

    private static string[] ReadIndexMap(JsonElement objectElement)
    {
        SortedDictionary<int, string> indexed = new();

        foreach (JsonProperty property in objectElement.EnumerateObject())
        {
            if (int.TryParse(property.Name, out int numericKey))
            {
                indexed[numericKey] = property.Value.GetString() ?? property.Value.ToString();
            }
            else if (property.Value.ValueKind == JsonValueKind.Number && property.Value.TryGetInt32(out int numericValue))
            {
                indexed[numericValue] = property.Name;
            }
        }

        if (indexed.Count == 0)
        {
            return Array.Empty<string>();
        }

        int maxIndex = 0;
        foreach (KeyValuePair<int, string> entry in indexed)
        {
            if (entry.Key > maxIndex)
            {
                maxIndex = entry.Key;
            }
        }

        string[] labels = new string[maxIndex + 1];
        for (int i = 0; i < labels.Length; i++)
        {
            labels[i] = indexed.TryGetValue(i, out string? value) ? value : string.Empty;
        }

        return labels;
    }

    private static DenseTensor<float> BuildInputTensor(byte[] imageBytes)
    {
        using Image<Rgb24> image = Image.Load<Rgb24>(imageBytes);
        if (image.Width != InputSize || image.Height != InputSize)
        {
            image.Mutate(context => context.Resize(InputSize, InputSize));
        }

        DenseTensor<float> tensor = new(new[] { 1, 3, InputSize, InputSize });
        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < InputSize; y++)
            {
                Span<Rgb24> row = accessor.GetRowSpan(y);
                for (int x = 0; x < InputSize; x++)
                {
                    Rgb24 pixel = row[x];
                    tensor[0, 0, y, x] = pixel.R;
                    tensor[0, 1, y, x] = pixel.G;
                    tensor[0, 2, y, x] = pixel.B;
                }
            }
        });

        return tensor;
    }

    private static float[] ExtractLogits(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
    {
        foreach (DisposableNamedOnnxValue result in results)
        {
            Tensor<float> outputTensor = result.AsTensor<float>();
            int length = (int)outputTensor.Length;
            float[] logits = new float[length];
            int index = 0;

            foreach (float value in outputTensor)
            {
                logits[index] = value;
                index++;
            }

            return logits;
        }

        return Array.Empty<float>();
    }

    private static (int BestIndex, float BestConfidence) ComputeTopSoftmax(float[] logits)
    {
        float maxLogit = logits[0];
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > maxLogit)
            {
                maxLogit = logits[i];
            }
        }

        float[] expValues = new float[logits.Length];
        double sumExp = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            float exp = MathF.Exp(logits[i] - maxLogit);
            expValues[i] = exp;
            sumExp += exp;
        }

        int bestIndex = 0;
        float bestProbability = 0.0f;
        for (int i = 0; i < expValues.Length; i++)
        {
            float probability = sumExp > 0.0 ? (float)(expValues[i] / sumExp) : 0.0f;
            if (probability > bestProbability)
            {
                bestProbability = probability;
                bestIndex = i;
            }
        }

        return (bestIndex, bestProbability);
    }

    private static string? ResolveFilePath(string[] directories, string fileName)
    {
        for (int i = 0; i < directories.Length; i++)
        {
            string candidate = Path.Combine(directories[i], fileName);
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    private static string ExtractLanguage(string modelKey)
    {
        int separatorIndex = modelKey.IndexOf('_');
        return separatorIndex > 0 ? modelKey.Substring(0, separatorIndex) : modelKey;
    }

    private static string NormalizeToken(string? value)
    {
        return string.IsNullOrWhiteSpace(value) ? string.Empty : value.Trim().ToLowerInvariant();
    }

    private static PredictionResult CreateErrorResult(string modelKey, bool isModelLoaded, string message)
    {
        return new PredictionResult
        {
            Letter = string.Empty,
            Confidence = 0.0f,
            InferenceMs = 0.0,
            ModelKey = modelKey,
            IsModelLoaded = isModelLoaded,
            ErrorMessage = message
        };
    }
}
