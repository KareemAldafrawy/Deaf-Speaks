namespace DeafSpeakerMvc.Models;

public sealed class PredictionResult
{
    public string Letter { get; set; } = string.Empty;

    public float Confidence { get; set; }

    public double InferenceMs { get; set; }

    public string ModelKey { get; set; } = string.Empty;

    public bool IsModelLoaded { get; set; }

    public string? ErrorMessage { get; set; }
}
