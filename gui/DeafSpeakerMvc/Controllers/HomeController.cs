using DeafSpeakerMvc.Models;
using DeafSpeakerMvc.Services;
using Microsoft.AspNetCore.Mvc;

namespace DeafSpeakerMvc.Controllers;

public sealed class HomeController : Controller
{
    private readonly IOnnxSignService _onnxSignService;

    public HomeController(IOnnxSignService onnxSignService)
    {
        _onnxSignService = onnxSignService;
    }

    public IActionResult Index()
    {
        WorkspaceViewModel viewModel = new()
        {
            AvailableModels = _onnxSignService.GetAvailableModels()
        };

        return View(viewModel);
    }
}
