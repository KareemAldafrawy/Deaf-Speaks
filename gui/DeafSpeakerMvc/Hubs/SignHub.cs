using DeafSpeakerMvc.Models;
using DeafSpeakerMvc.Services;
using Microsoft.AspNetCore.SignalR;

namespace DeafSpeakerMvc.Hubs;

public sealed class SignHub : Hub
{
    private readonly IOnnxSignService _onnxSignService;

    public SignHub(IOnnxSignService onnxSignService)
    {
        _onnxSignService = onnxSignService;
    }

    public PredictionResult PredictFrame(string base64Image, string lang, string mode)
    {
        string normalizedLang = string.IsNullOrWhiteSpace(lang) ? string.Empty : lang.Trim().ToLowerInvariant();
        string normalizedMode = string.IsNullOrWhiteSpace(mode) ? string.Empty : mode.Trim().ToLowerInvariant();
        string modelKey = $"{normalizedLang}_{normalizedMode}";

        if (string.IsNullOrWhiteSpace(base64Image))
        {
            return new PredictionResult
            {
                Letter = string.Empty,
                Confidence = 0.0f,
                InferenceMs = 0.0,
                ModelKey = modelKey,
                IsModelLoaded = false,
                ErrorMessage = "Empty base64 frame received."
            };
        }

        string payload = StripDataUriPrefix(base64Image);

        byte[] imageBytes;
        try
        {
            imageBytes = Convert.FromBase64String(payload);
        }
        catch (FormatException)
        {
            return new PredictionResult
            {
                Letter = string.Empty,
                Confidence = 0.0f,
                InferenceMs = 0.0,
                ModelKey = modelKey,
                IsModelLoaded = false,
                ErrorMessage = "Invalid base64 image payload."
            };
        }

        return _onnxSignService.Predict(imageBytes, normalizedLang, normalizedMode);
    }

    private static string StripDataUriPrefix(string input)
    {
        int commaIndex = input.IndexOf(',');
        if (commaIndex >= 0 && input.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            return input.Substring(commaIndex + 1);
        }

        return input;
    }
}
