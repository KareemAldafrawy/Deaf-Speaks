namespace DeafSpeakerMvc.Models;

public sealed class WorkspaceViewModel
{
    public IReadOnlyDictionary<string, bool> AvailableModels { get; set; } =
        new Dictionary<string, bool>
        {
            ["ar_scratch"] = false,
            ["ar_finetuned"] = false,
            ["en_scratch"] = false,
            ["en_finetuned"] = false
        };

    public bool IsModelAvailable(string key)
    {
        return AvailableModels.TryGetValue(key, out bool loaded) && loaded;
    }

    public bool HasAnyLoadedModel()
    {
        foreach (KeyValuePair<string, bool> entry in AvailableModels)
        {
            if (entry.Value)
            {
                return true;
            }
        }

        return false;
    }
}
