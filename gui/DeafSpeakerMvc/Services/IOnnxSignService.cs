using DeafSpeakerMvc.Models;

namespace DeafSpeakerMvc.Services;

public interface IOnnxSignService : IDisposable
{
    IReadOnlyDictionary<string, bool> GetAvailableModels();

    PredictionResult Predict(byte[] imageBytes, string lang, string mode);
}
